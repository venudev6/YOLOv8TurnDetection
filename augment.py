import cv2, os, random, math
from albumentations import Compose, HorizontalFlip, RandomBrightnessContrast, Rotate, ShiftScaleRotate, Blur, BboxParams
src_img=r"C:/AI_Projects/YOLO/datasets/train/images"
src_lab=r"C:/AI_Projects/YOLO/datasets/train/labels"
dst_img=r"C:/AI_Projects/YOLO/datasets/train/images_aug"
dst_lab=r"C:/AI_Projects/YOLO/datasets/train/labels_aug"
os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_lab, exist_ok=True)
aug = Compose([
    Rotate(limit=5, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.8),
    ShiftScaleRotate(shift_limit=0.02, scale_limit=0.05, rotate_limit=0, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.9),
    RandomBrightnessContrast(0.2,0.2,p=0.8),
    HorizontalFlip(p=0.3),
    Blur(blur_limit=3,p=0.3)
], bbox_params=BboxParams(format='yolo', label_fields=['class_labels']))
def load_labels(path):
    boxes=[]; labels=[]
    with open(path,'r') as f:
        for line in f:
            p=line.strip().split()
            if len(p)==5:
                labels.append(int(p[0]))
                boxes.append([float(x) for x in p[1:]])
    return boxes, labels
count=0
for name in os.listdir(src_img):
    if not name.lower().endswith(('.jpg','.jpeg','.png')): continue
    img_path=os.path.join(src_img,name)
    lab_path=os.path.join(src_lab,os.path.splitext(name)[0]+'.txt')
    if not os.path.exists(lab_path): continue
    image=cv2.imread(img_path)
    boxes,labels=load_labels(lab_path)
    if not boxes: continue
    for i in range(35):  # ~210 aug from 6 originals
        try:
            augmented=aug(image=image, bboxes=boxes, class_labels=labels)
            imgA=augmented['image']
            bboxes=augmented['bboxes']
            out_name=f"{os.path.splitext(name)[0]}_aug{i}.jpg"
            out_img=os.path.join(dst_img,out_name)
            out_lab=os.path.join(dst_lab,out_name.replace('.jpg','.txt'))
            cv2.imwrite(out_img,imgA)
            with open(out_lab,'w') as f:
                for cls,(x,y,w,h) in zip(labels,bboxes):
                    f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\\n")
            count += 1
        except Exception as e:
            print('skip', name, e)
print('Augmented images saved:', count)

