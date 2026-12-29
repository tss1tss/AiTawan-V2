"""Object-detection models, all trained from scratch (no pretrained weights).

YOLOv3, YOLOv3-tiny, YOLOv4, YOLOv4-tiny
    Written for AiTawan from the published papers (Redmon & Farhadi 2018 "YOLOv3: An Incremental Improvement";
    Bochkovskiy et al. 2020 "YOLOv4: Optimal Speed and Accuracy of Object Detection"). No Darknet or Ultralytics
    code or weights are used. Layer layout follows the papers: Darknet-53 / CSPDarknet-53 (Mish) backbones,
    FPN (v3) or SPP + PANet (v4) necks, 3 output scales (2 for the tiny versions), 3 anchors per scale.
    Choices of this implementation (documented, not claimed to be identical to Darknet):
    * box loss = CIoU for every version (YOLOv4 paper), objectness / class = binary cross-entropy,
      negatives whose predicted box overlaps a ground-truth box with IoU > 0.7 are ignored (YOLOv3 paper)
    * a ground-truth box is assigned to its best anchor and to every other anchor with shape-IoU > 0.213
    * xy = (sigmoid * s - (s - 1) / 2 + cell) * stride with s = 1.05 (YOLOv4 "grid sensitivity"); wh = anchor *
      exp(t) with t clamped to 4 for numerical safety
    * output biases start at a 1 % prior probability (focal-loss paper) so training from scratch is stable
    * anchors come from k-means on the user's training boxes (aitawan_trainer.detection.anchors)

torchvision detectors (BSD-3 code, weights=None and weights_backbone=None):
    FCOS, RetinaNet, Faster R-CNN (ResNet-50 FPN) and SSDlite320 (MobileNetV3), wrapped to the same interface.

Interface used by the stepper / predictor:
    loss(images (B,3,S,S) in [0,1], targets [{"boxes": (n,4) xyxy px, "labels": (n,)}]) -> (total, {name: value})
    detect(images, conf, iou, max_det) -> [{"boxes", "scores", "labels"}] in input pixels
"""

from __future__ import annotations

import math

import torch
from torch import nn

BN_EPS = 1e-3
BN_MOMENTUM = 0.03
PRIOR = 0.01


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def _act(kind: str) -> nn.Module:
    return nn.Mish(inplace=True) if kind == "mish" else nn.LeakyReLU(0.1, inplace=True)


class Conv(nn.Sequential):
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, act: str = "leaky"):
        super().__init__(nn.Conv2d(c1, c2, k, s, k // 2, bias=False),
                         nn.BatchNorm2d(c2, eps=BN_EPS, momentum=BN_MOMENTUM), _act(act))


class Residual(nn.Module):
    def __init__(self, c: int, hidden: int, act: str):
        super().__init__()
        self.a = Conv(c, hidden, 1, act=act)
        self.b = Conv(hidden, c, 3, act=act)

    def forward(self, x):
        return x + self.b(self.a(x))


class DarknetStage(nn.Sequential):
    """YOLOv3 Darknet-53 stage: stride-2 conv + n residual blocks."""

    def __init__(self, c1: int, c2: int, n: int):
        super().__init__(Conv(c1, c2, 3, 2), *[Residual(c2, c2 // 2, "leaky") for _ in range(n)])


class CSPStage(nn.Module):
    """YOLOv4 CSPDarknet-53 stage: stride-2 conv, split into two 1x1 branches, residual blocks on one, merge."""

    def __init__(self, c1: int, c2: int, n: int, first: bool = False):
        super().__init__()
        h = c2 if first else c2 // 2
        self.down = Conv(c1, c2, 3, 2, "mish")
        self.part_a = Conv(c2, h, 1, act="mish")
        self.part_b = Conv(c2, h, 1, act="mish")
        self.blocks = nn.Sequential(*[Residual(h, c2 // 2 if first else h, "mish") for _ in range(n)])
        self.post = Conv(h, h, 1, act="mish")
        self.merge = Conv(2 * h, c2, 1, act="mish")

    def forward(self, x):
        x = self.down(x)
        return self.merge(torch.cat([self.post(self.blocks(self.part_b(x))), self.part_a(x)], 1))


class SPP(nn.Module):
    def __init__(self):
        super().__init__()
        self.pools = nn.ModuleList(nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13))

    def forward(self, x):
        return torch.cat([p(x) for p in self.pools[::-1]] + [x], 1)


def conv_set(c1: int, c: int) -> nn.Sequential:
    """1x1 c, 3x3 2c, 1x1 c, 3x3 2c, 1x1 c (the 5-conv blocks of the YOLOv3/v4 necks)."""
    return nn.Sequential(Conv(c1, c, 1), Conv(c, 2 * c, 3), Conv(2 * c, c, 1), Conv(c, 2 * c, 3), Conv(2 * c, c, 1))


class TinyCSP(nn.Module):
    """YOLOv4-tiny block: conv, keep the second half of the channels, two convs, 1x1, concat, maxpool."""

    def __init__(self, c: int):
        super().__init__()
        self.c1 = Conv(c, c, 3)
        self.c2 = Conv(c // 2, c // 2, 3)
        self.c3 = Conv(c // 2, c // 2, 3)
        self.c4 = Conv(c, c, 1)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.c1(x)
        half = x[:, x.shape[1] // 2:]
        a = self.c2(half)
        b = self.c3(a)
        feat = self.c4(torch.cat([b, a], 1))
        return self.pool(torch.cat([x, feat], 1)), feat


def _head(c: int, na: int, nc: int) -> nn.Conv2d:
    return nn.Conv2d(c, na * (5 + nc), 1, 1, 0, bias=True)


# ---------------------------------------------------------------------------
# YOLO networks (return raw maps, highest resolution first)
# ---------------------------------------------------------------------------


class YOLOv3Net(nn.Module):
    strides = (8, 16, 32)

    def __init__(self, nc: int, na: int = 3):
        super().__init__()
        self.stem = Conv(3, 32, 3)
        self.s1 = DarknetStage(32, 64, 1)
        self.s2 = DarknetStage(64, 128, 2)
        self.s3 = DarknetStage(128, 256, 8)
        self.s4 = DarknetStage(256, 512, 8)
        self.s5 = DarknetStage(512, 1024, 4)
        self.set5 = conv_set(1024, 512)
        self.out5 = nn.Sequential(Conv(512, 1024, 3), _head(1024, na, nc))
        self.lat5 = Conv(512, 256, 1)
        self.set4 = conv_set(256 + 512, 256)
        self.out4 = nn.Sequential(Conv(256, 512, 3), _head(512, na, nc))
        self.lat4 = Conv(256, 128, 1)
        self.set3 = conv_set(128 + 256, 128)
        self.out3 = nn.Sequential(Conv(128, 256, 3), _head(256, na, nc))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def heads(self):
        return [self.out3[-1], self.out4[-1], self.out5[-1]]

    def forward(self, x):
        c3 = self.s3(self.s2(self.s1(self.stem(x))))
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        p5 = self.set5(c5)
        p4 = self.set4(torch.cat([self.up(self.lat5(p5)), c4], 1))
        p3 = self.set3(torch.cat([self.up(self.lat4(p4)), c3], 1))
        return [self.out3(p3), self.out4(p4), self.out5(p5)]


class YOLOv3TinyNet(nn.Module):
    strides = (16, 32)

    def __init__(self, nc: int, na: int = 3):
        super().__init__()
        mp = nn.MaxPool2d(2, 2)
        self.body16 = nn.Sequential(Conv(3, 16, 3), mp, Conv(16, 32, 3), nn.MaxPool2d(2, 2), Conv(32, 64, 3),
                                    nn.MaxPool2d(2, 2), Conv(64, 128, 3), nn.MaxPool2d(2, 2), Conv(128, 256, 3))
        self.body32 = nn.Sequential(nn.MaxPool2d(2, 2), Conv(256, 512, 3), nn.ZeroPad2d((0, 1, 0, 1)),
                                    nn.MaxPool2d(2, 1), Conv(512, 1024, 3), Conv(1024, 256, 1))
        self.out32 = nn.Sequential(Conv(256, 512, 3), _head(512, na, nc))
        self.lat = Conv(256, 128, 1)
        self.out16 = nn.Sequential(Conv(128 + 256, 256, 3), _head(256, na, nc))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def heads(self):
        return [self.out16[-1], self.out32[-1]]

    def forward(self, x):
        r16 = self.body16(x)
        r32 = self.body32(r16)
        return [self.out16(torch.cat([self.up(self.lat(r32)), r16], 1)), self.out32(r32)]


class YOLOv4Net(nn.Module):
    strides = (8, 16, 32)

    def __init__(self, nc: int, na: int = 3):
        super().__init__()
        self.stem = Conv(3, 32, 3, act="mish")
        self.s1 = CSPStage(32, 64, 1, first=True)
        self.s2 = CSPStage(64, 128, 2)
        self.s3 = CSPStage(128, 256, 8)
        self.s4 = CSPStage(256, 512, 8)
        self.s5 = CSPStage(512, 1024, 4)
        self.pre_spp = nn.Sequential(Conv(1024, 512, 1), Conv(512, 1024, 3), Conv(1024, 512, 1))
        self.spp = SPP()
        self.post_spp = nn.Sequential(Conv(2048, 512, 1), Conv(512, 1024, 3), Conv(1024, 512, 1))
        self.lat5 = Conv(512, 256, 1)
        self.c4_in = Conv(512, 256, 1)
        self.set4 = conv_set(512, 256)
        self.lat4 = Conv(256, 128, 1)
        self.c3_in = Conv(256, 128, 1)
        self.set3 = conv_set(256, 128)
        self.out3 = nn.Sequential(Conv(128, 256, 3), _head(256, na, nc))
        self.down3 = Conv(128, 256, 3, 2)
        self.pan4 = conv_set(512, 256)
        self.out4 = nn.Sequential(Conv(256, 512, 3), _head(512, na, nc))
        self.down4 = Conv(256, 512, 3, 2)
        self.pan5 = conv_set(1024, 512)
        self.out5 = nn.Sequential(Conv(512, 1024, 3), _head(1024, na, nc))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def heads(self):
        return [self.out3[-1], self.out4[-1], self.out5[-1]]

    def forward(self, x):
        c3 = self.s3(self.s2(self.s1(self.stem(x))))
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        p5 = self.post_spp(self.spp(self.pre_spp(c5)))
        p4 = self.set4(torch.cat([self.c4_in(c4), self.up(self.lat5(p5))], 1))
        p3 = self.set3(torch.cat([self.c3_in(c3), self.up(self.lat4(p4))], 1))
        n4 = self.pan4(torch.cat([self.down3(p3), p4], 1))
        n5 = self.pan5(torch.cat([self.down4(n4), p5], 1))
        return [self.out3(p3), self.out4(n4), self.out5(n5)]


class YOLOv4TinyNet(nn.Module):
    strides = (16, 32)

    def __init__(self, nc: int, na: int = 3):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 32, 3, 2), Conv(32, 64, 3, 2))
        self.b1 = TinyCSP(64)
        self.b2 = TinyCSP(128)
        self.b3 = TinyCSP(256)
        self.c5 = Conv(512, 512, 3)
        self.neck = Conv(512, 256, 1)
        self.out32 = nn.Sequential(Conv(256, 512, 3), _head(512, na, nc))
        self.lat = Conv(256, 128, 1)
        self.out16 = nn.Sequential(Conv(128 + 256, 256, 3), _head(256, na, nc))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def heads(self):
        return [self.out16[-1], self.out32[-1]]

    def forward(self, x):
        x, _ = self.b1(self.stem(x))
        x, _ = self.b2(x)
        x, feat16 = self.b3(x)
        p = self.neck(self.c5(x))
        return [self.out16(torch.cat([self.up(self.lat(p)), feat16], 1)), self.out32(p)]


YOLO_NETS = {"yolov3": YOLOv3Net, "yolov3-tiny": YOLOv3TinyNet, "yolov4": YOLOv4Net, "yolov4-tiny": YOLOv4TinyNet}
YOLO_SCALE_XY = {"yolov3": 1.0, "yolov3-tiny": 1.0, "yolov4": 1.05, "yolov4-tiny": 1.05}


# ---------------------------------------------------------------------------
# box helpers
# ---------------------------------------------------------------------------


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N, M) IoU of xyxy boxes."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (br - tl).clamp(min=0).prod(2)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def ciou(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Complete IoU of matching rows of xyxy boxes (Zheng et al. 2020)."""
    eps = 1e-7
    pw, ph = (p[:, 2] - p[:, 0]).clamp(min=eps), (p[:, 3] - p[:, 1]).clamp(min=eps)
    tw, th = (t[:, 2] - t[:, 0]).clamp(min=eps), (t[:, 3] - t[:, 1]).clamp(min=eps)
    iw = (torch.min(p[:, 2], t[:, 2]) - torch.max(p[:, 0], t[:, 0])).clamp(min=0)
    ih = (torch.min(p[:, 3], t[:, 3]) - torch.max(p[:, 1], t[:, 1])).clamp(min=0)
    inter = iw * ih
    union = pw * ph + tw * th - inter + eps
    iou = inter / union
    cw = torch.max(p[:, 2], t[:, 2]) - torch.min(p[:, 0], t[:, 0])
    ch = torch.max(p[:, 3], t[:, 3]) - torch.min(p[:, 1], t[:, 1])
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((p[:, 0] + p[:, 2] - t[:, 0] - t[:, 2]) ** 2 + (p[:, 1] + p[:, 3] - t[:, 1] - t[:, 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


def nms_results(boxes, scores, labels, iou: float, max_det: int) -> dict:
    from torchvision.ops import batched_nms  # noqa: PLC0415

    keep = batched_nms(boxes, scores, labels, iou)[:max_det]
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}


# ---------------------------------------------------------------------------
# YOLO detector (network + decoding + loss)
# ---------------------------------------------------------------------------


class YOLODetector(nn.Module):
    IOU_T = 0.213           # extra anchors for a ground truth (YOLOv4 iou_thresh)
    IGNORE_T = 0.7          # negatives overlapping a ground truth more than this are not penalised
    GAIN = {"box": 0.07, "obj": 1.0, "cls": 1.0}      # YOLOv4 iou_normalizer / obj / cls normalizers

    def __init__(self, arch: str, nc: int, anchors: list[tuple[float, float]], input_size: int):
        super().__init__()
        self.arch = arch
        self.nc = nc
        self.net = YOLO_NETS[arch](nc)
        self.strides = self.net.strides
        nl = len(self.strides)
        if len(anchors) != 3 * nl:
            raise ValueError(f"{arch} needs {3 * nl} anchors, got {len(anchors)}")
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32).view(nl, 3, 2))
        self.scale_xy = YOLO_SCALE_XY[arch]
        self.input_size = input_size
        self._init_biases()

    def _init_biases(self):
        b = -math.log((1 - PRIOR) / PRIOR)
        for head in self.net.heads():
            bias = head.bias.data.view(3, 5 + self.nc)
            bias[:, :4] = 0.0
            bias[:, 4] = b
            bias[:, 5:] = b

    def _decode(self, outs: list[torch.Tensor]):
        """[(B, na, G, G, 5+nc) raw], [(B, na, G, G, 4) xyxy px decoded]."""
        raws, boxes = [], []
        for i, o in enumerate(outs):
            b, _, g_h, g_w = o.shape
            o = o.float().view(b, 3, 5 + self.nc, g_h, g_w).permute(0, 1, 3, 4, 2).contiguous()
            gy, gx = torch.meshgrid(torch.arange(g_h, device=o.device), torch.arange(g_w, device=o.device),
                                    indexing="ij")
            s = self.strides[i]
            k = self.scale_xy
            cx = (torch.sigmoid(o[..., 0]) * k - (k - 1) / 2 + gx) * s
            cy = (torch.sigmoid(o[..., 1]) * k - (k - 1) / 2 + gy) * s
            anc = self.anchors[i].view(1, 3, 1, 1, 2)
            wh = torch.exp(o[..., 2:4].clamp(max=4.0)) * anc
            xyxy = torch.stack([cx - wh[..., 0] / 2, cy - wh[..., 1] / 2, cx + wh[..., 0] / 2, cy + wh[..., 1] / 2],
                               -1)
            raws.append(o)
            boxes.append(xyxy)
        return raws, boxes

    def forward(self, x):
        return self.net(x)

    def loss(self, images: torch.Tensor, targets: list[dict]):
        outs = self.net(images)
        raws, boxes = self._decode(outs)
        dev = images.device
        bsz = images.shape[0]
        bce = nn.functional.binary_cross_entropy_with_logits
        l_box = torch.zeros((), device=dev)
        l_obj = torch.zeros((), device=dev)
        l_cls = torch.zeros((), device=dev)
        all_anchors = self.anchors.view(-1, 2)
        n_pos = 0
        for i, (raw, pbox) in enumerate(zip(raws, boxes, strict=True)):
            _, na, g_h, g_w, _ = raw.shape
            s = self.strides[i]
            obj_t = torch.zeros(raw.shape[:4], device=dev)
            ignore = torch.zeros(raw.shape[:4], dtype=torch.bool, device=dev)
            pos_b, pos_a, pos_y, pos_x, pos_t, pos_c = [], [], [], [], [], []
            for bi, t in enumerate(targets):
                gt = t["boxes"].to(dev).float().view(-1, 4)
                if not len(gt):
                    continue
                with torch.no_grad():                         # ignore region for negatives (YOLOv3)
                    ious = box_iou(pbox[bi].reshape(-1, 4), gt).max(1).values.view(na, g_h, g_w)
                    ignore[bi] = ious > self.IGNORE_T
                wh = (gt[:, 2:] - gt[:, :2]).clamp(min=1e-3)
                inter = torch.min(wh[:, None], all_anchors[None]).prod(2)
                shape_iou = inter / (wh.prod(1)[:, None] + all_anchors.prod(1)[None] - inter)
                best = shape_iou.argmax(1)
                labels = t["labels"].to(dev).long().view(-1)
                for a in range(na):
                    gidx = i * na + a
                    sel = (shape_iou[:, gidx] > self.IOU_T) | (best == gidx)
                    g = gt[sel]                        # may be empty: no GPU sync for a check
                    cx = ((g[:, 0] + g[:, 2]) / 2 / s).long().clamp(0, g_w - 1)
                    cy = ((g[:, 1] + g[:, 3]) / 2 / s).long().clamp(0, g_h - 1)
                    n = len(g)
                    pos_b.append(torch.full((n,), bi, device=dev, dtype=torch.long))
                    pos_a.append(torch.full((n,), a, device=dev, dtype=torch.long))
                    pos_y.append(cy)
                    pos_x.append(cx)
                    pos_t.append(g)
                    pos_c.append(labels[sel])
            if pos_b:
                b_, a_, y_, x_ = (torch.cat(v) for v in (pos_b, pos_a, pos_y, pos_x))
                tbox, tcls = torch.cat(pos_t), torch.cat(pos_c)
                pb = pbox[b_, a_, y_, x_]
                size_w = 2.0 - (tbox[:, 2] - tbox[:, 0]) * (tbox[:, 3] - tbox[:, 1]) / float(self.input_size ** 2)
                l_box = l_box + ((1.0 - ciou(pb, tbox)) * size_w).sum()
                obj_t[b_, a_, y_, x_] = 1.0
                ignore[b_, a_, y_, x_] = False
                if self.nc > 1:
                    cls_t = torch.zeros((len(tcls), self.nc), device=dev)
                    cls_t[torch.arange(len(tcls), device=dev), tcls] = 1.0
                    l_cls = l_cls + bce(raw[b_, a_, y_, x_, 5:], cls_t, reduction="sum")
                n_pos += len(b_)
            obj_loss = bce(raw[..., 4], obj_t, reduction="none")
            l_obj = l_obj + obj_loss[~ignore].sum()
        l_box = l_box * self.GAIN["box"] / bsz
        l_obj = l_obj * self.GAIN["obj"] / bsz
        l_cls = l_cls * self.GAIN["cls"] / bsz
        total = l_box + l_obj + l_cls
        return total, {"loss": float(total.detach()), "box": float(l_box.detach()), "obj": float(l_obj.detach()),
                       "cls": float(l_cls.detach()), "positives": n_pos}

    @torch.no_grad()
    def detect(self, images: torch.Tensor, conf: float = 0.001, iou: float = 0.45, max_det: int = 300):
        raws, boxes = self._decode(self.net(images))
        out = []
        for bi in range(images.shape[0]):
            all_b, all_s, all_l = [], [], []
            for raw, pb in zip(raws, boxes, strict=True):
                r = raw[bi].reshape(-1, 5 + self.nc)
                b = pb[bi].reshape(-1, 4)
                obj = torch.sigmoid(r[:, 4])
                if self.nc > 1:
                    cls_p = torch.sigmoid(r[:, 5:]) * obj[:, None]
                    idx, cls = (cls_p > conf).nonzero(as_tuple=True)
                    all_b.append(b[idx])
                    all_s.append(cls_p[idx, cls])
                    all_l.append(cls)
                else:
                    keep = obj > conf
                    all_b.append(b[keep])
                    all_s.append(obj[keep])
                    all_l.append(torch.zeros(int(keep.sum()), dtype=torch.long, device=b.device))
            b, s, lab = torch.cat(all_b), torch.cat(all_s), torch.cat(all_l)
            if len(s) > 10000:
                top = s.topk(10000).indices
                b, s, lab = b[top], s[top], lab[top]
            b = b.clamp(0, self.input_size)
            out.append(nms_results(b, s, lab, iou, max_det))
        return out


# ---------------------------------------------------------------------------
# torchvision detectors
# ---------------------------------------------------------------------------

TV_ARCHS = ("fcos_resnet50_fpn", "retinanet_resnet50_fpn", "fasterrcnn_resnet50_fpn", "ssdlite320_mobilenet_v3")


class TorchvisionDetector(nn.Module):
    """Faster R-CNN / SSD reserve label 0 for the background (our class + 1); RetinaNet / FCOS use sigmoid
    heads without a background column (our class index as is)."""

    def __init__(self, arch: str, nc: int, input_size: int):
        super().__init__()
        from torchvision.models import detection as D  # noqa: PLC0415, N812

        self.arch = arch
        self.nc = nc
        self.input_size = input_size
        self.shift = 1 if arch in ("fasterrcnn_resnet50_fpn", "ssdlite320_mobilenet_v3") else 0
        common = {"weights": None, "weights_backbone": None, "num_classes": nc + self.shift}
        if arch == "fcos_resnet50_fpn":
            self.net = D.fcos_resnet50_fpn(**common, min_size=input_size, max_size=input_size, score_thresh=0.001,
                                           detections_per_img=300, nms_thresh=0.45)
        elif arch == "retinanet_resnet50_fpn":
            self.net = D.retinanet_resnet50_fpn(**common, min_size=input_size, max_size=input_size,
                                                score_thresh=0.001, detections_per_img=300, nms_thresh=0.45)
        elif arch == "fasterrcnn_resnet50_fpn":
            self.net = D.fasterrcnn_resnet50_fpn(**common, min_size=input_size, max_size=input_size,
                                                 box_score_thresh=0.001, box_detections_per_img=300,
                                                 box_nms_thresh=0.45)
        elif arch == "ssdlite320_mobilenet_v3":
            self.net = D.ssdlite320_mobilenet_v3_large(**common, score_thresh=0.001, detections_per_img=300,
                                                       nms_thresh=0.45)
        else:
            raise NotImplementedError(arch)

    def forward(self, x):
        return self.net(list(x))

    def loss(self, images: torch.Tensor, targets: list[dict]):
        dev = images.device
        if not self.net.training:
            self.net.train()
        tv_targets = [{"boxes": t["boxes"].to(dev).float().view(-1, 4),
                       "labels": t["labels"].to(dev).long().view(-1) + self.shift} for t in targets]
        imgs = list(images)
        if len(imgs) == 1:          # BatchNorm on SSDlite's 1x1 maps needs >= 2 samples: same image twice
            imgs, tv_targets = imgs * 2, tv_targets * 2
        losses = self.net(imgs, tv_targets)
        losses = {k: v.float() for k, v in losses.items()}
        total = sum(losses.values())
        parts = {"loss": float(total.detach())}
        parts.update({k.replace("loss_", ""): float(v.detach()) for k, v in losses.items()})
        return total, parts

    @torch.no_grad()
    def detect(self, images: torch.Tensor, conf: float = 0.001, iou: float = 0.45, max_det: int = 300):
        was = self.net.training
        self.net.eval()                 # torchvision returns detections only in eval mode
        try:
            results = self.net(list(images))
        finally:
            self.net.train(was)
        out = []
        for r in results:
            keep = (r["scores"] >= conf) & (r["labels"] >= self.shift)
            out.append({"boxes": r["boxes"][keep][:max_det].float(), "scores": r["scores"][keep][:max_det].float(),
                        "labels": r["labels"][keep][:max_det] - self.shift})
        return out


def build_detector(arch: str, nc: int, input_size: int, anchors: list[tuple[float, float]] | None = None):
    if arch in YOLO_NETS:
        if anchors is None:
            raise ValueError("YOLO models need anchors")
        return YOLODetector(arch, nc, anchors, input_size)
    if arch in TV_ARCHS:
        return TorchvisionDetector(arch, nc, input_size)
    raise NotImplementedError(f"detection model '{arch}' is not available")


def anchor_count(arch: str) -> int:
    return 3 * len(YOLO_NETS[arch].strides) if arch in YOLO_NETS else 0
