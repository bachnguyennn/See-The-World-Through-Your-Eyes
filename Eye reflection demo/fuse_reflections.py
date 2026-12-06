"""Fuse the selected, flattened Capture 1 views in the Computer Vision project."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def register(reference, image):
    """Match local features, then refine locally with forward/backward optical flow."""
    sift = cv.SIFT_create(contrastThreshold=.008)
    base = gray(reference)
    other = gray(image)
    kp, desc = sift.detectAndCompute(base, None)
    kp2, desc2 = sift.detectAndCompute(other, None)
    if desc is None or desc2 is None or len(desc2) < 2:
        return None
    matches = [a for a, b in cv.BFMatcher().knnMatch(desc, desc2, k=2) if a.distance < .79*b.distance]
    if len(matches) < 6:
        return None
    src = np.float32([kp[m.queryIdx].pt for m in matches])
    dst = np.float32([kp2[m.trainIdx].pt for m in matches])
    matrix, inliers = cv.estimateAffine2D(src, dst, ransacReprojThreshold=7)
    if matrix is None or inliers.sum() < 6:
        return None
    scales = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if min(scales) < .5 or max(scales) > 2 or np.linalg.det(matrix[:, :2]) <= 0:
        return None
    h, w = base.shape
    grid = np.indices((w,h), dtype=np.float32).T.copy()
    coarse = cv.warpAffine(other, matrix, (w,h), flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                           borderMode=cv.BORDER_REPLICATE)
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = flow.calc(base, coarse, None)
    backward = flow.calc(coarse, base, None)
    displaced = grid + forward
    returned = cv.remap(backward, displaced, None, cv.INTER_LINEAR)
    cycle = np.linalg.norm(forward + returned, axis=2)
    coords = cv.transform(displaced, matrix)
    warped = cv.remap(image, coords, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    x,y = coords.transpose(2,0,1)
    interior = (x>3)&(x<w-4)&(y>3)&(y<h-4)
    # A region must agree across a neighborhood, not only at one similarly
    # colored pixel. Fade weights smoothly near occlusions and missing data.
    base_color=reference.astype(np.float32)
    residual=warped.astype(np.float32)-base_color
    error=cv.GaussianBlur(np.mean(np.abs(residual),axis=2),(0,0),4)
    consistency=cv.GaussianBlur(np.exp(-(cycle/2.5)**2),(0,0),5)
    weight=interior*consistency*np.exp(-(error/22)**2)
    # Preserve reference lighting. Transfer only modest, local variations
    # from the registered views; suppress broad iris shadows and bright glints.
    local=residual-cv.GaussianBlur(residual,(0,0),7)
    warped=base_color+np.clip(local,-12,12)
    return warped, weight, int(inliers.sum())


def enhance(image):
    """Regularized luminance deconvolution with an assumed Gaussian blur, then tone mapping."""
    ycc = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)
    lum = ycc[:,:,0].astype(np.float32)
    padded = cv.copyMakeBorder(lum, 48,48,48,48,cv.BORDER_REFLECT_101)
    fy = np.fft.fftfreq(padded.shape[0])[:,None]
    fx = np.fft.rfftfreq(padded.shape[1])[None,:]
    transfer = np.exp(-2*np.pi**2 * 5.0**2 * (fx**2+fy**2))
    regularization = .032
    gain = transfer*(1+regularization)/(transfer**2+regularization)
    latent = np.fft.irfft2(np.fft.rfft2(padded)*gain, s=padded.shape, axes=(0,1)).real[48:-48,48:-48]
    lum += np.clip(latent-lum,-24,24)
    adjusted = np.uint8(np.clip(lum,0,255))
    local = cv.createCLAHE(clipLimit=1.5,tileGridSize=(4,4)).apply(adjusted)
    lift=cv.addWeighted(adjusted,.55,local,.45,0).astype(np.float32)
    # Fixed display curve for both comparison panels.
    ycc[:,:,0] = np.uint8(255*np.clip((lift-13)/219,0,1)**.86)
    return cv.cvtColor(ycc,cv.COLOR_YCrCb2BGR)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True,help='Project/data')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    cv.setRNGSeed(7)
    joint=args.data/'joint_dl/Joint'
    records=json.loads((joint/'capture_1_joint/joint_branch.json').read_text())['frames']
    def load(name):
        path=joint/'capture_1_both'/name/records[name]['branch']/'view_forward.png'
        image=cv.imread(str(path))
        if image is None: raise FileNotFoundError(path)
        return image
    refname='DSC00191-Enhanced-NR'
    ref=load(refname)
    weights=np.ones(ref.shape[:2],np.float32)
    total=ref.astype(np.float32)
    used=1
    for name in sorted(records):
        if name==refname: continue
        aligned=register(ref,load(name))
        if aligned is None:
            print(name,'rejected: insufficient feature matches')
            continue
        warped, weight, inliers=aligned
        share=np.mean(weight>.1)
        print(name, inliers,'inliers; usable portion',round(share,3))
        if share<.09: continue
        total+=warped*weight[:,:,None]
        weights+=weight
        used+=1
    merged=np.uint8(np.rint(total/weights[:,:,None]))
    result=enhance(merged)
    args.out.mkdir(exist_ok=True,parents=True)
    def save(name,img):
        if not cv.imwrite(str(args.out/name),img): raise OSError(name)
    save('Fused reflection.png',result)
    panels=[('Original single frame',ref),('Single frame + enhancement',enhance(ref)),
            ('Frame fusion + same enhancement',result)]
    board=Image.new('RGB',(len(panels)*512,562),'#f7f5ec')
    draw=ImageDraw.Draw(board)
    for i,(title,im) in enumerate(panels):
        draw.text((512*i+10,12),title,fill='#192e30',font_size=21)
        board.paste(Image.fromarray(cv.cvtColor(im,cv.COLOR_BGR2RGB)),(512*i,50))
    board.save(args.out/'Fusion comparison.png')
    print('Frames used:',used,'of',len(records),'Median summed weight:',np.median(weights))


if __name__ == '__main__':
    main()
