"""Optional 17-keypoint person proposals, no online model loading."""
from .get_pose import MODEL


class Pose:
    def __init__(self,device="cuda"):
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        net=keypointrcnn_resnet50_fpn(weights=None,weights_backbone=None,box_score_thresh=.33,
                                       box_detections_per_img=20)
        net.load_state_dict(torch.load(MODEL,map_location="cpu",weights_only=True))
        self.net=net.eval().to(device)
        self.device=device

    def __call__(self,image):
        import torch
        from torchvision.transforms.functional import to_tensor
        w,h=image.size
        with torch.inference_mode():
            raw=self.net([to_tensor(image.convert("RGB")).to(self.device)])[0]
        results=[]
        for box,conf,points,scores in zip(*[raw[k].cpu().tolist() for k in ("boxes","scores","keypoints","keypoints_scores")]):
            b=[round(t/(w,h)[i%2],6) for i,t in enumerate(box)]
            if b[2]<=b[0] or b[3]<=b[1]:
                continue
            kps=[[round(p[0]/w,6),round(p[1]/h,6),round(s,3)] for p,s in zip(points,scores)]
            results.append(dict(box=b,points=kps,confidence=round(conf,6)))
        return results
