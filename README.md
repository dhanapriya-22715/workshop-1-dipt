# Workshop -1 Adding Sunglasses to Your Passport Photo Using OpenCV
## Name : Dhanappriya S
## Reg NO :212224230056
## Aim:
To overlay a pair of sunglasses onto a passport-style face photograph using OpenCV in Python by scaling, aligning, and alpha-blending the images.

## Procedure:

1. **Load Images:** Import `cv2`, `numpy`, and `matplotlib`, then load the target face image (`08.JPG`) and the transparent sunglasses PNG (`sunglass.png`) with its alpha channel (`-1`).
2. **Crop and Scale Sunglasses:** Crop excess transparent borders around the sunglasses. Calculate the midpoint and Euclidean distance between the pupils on the face image and the lens centres on the sunglasses image to compute a uniform scaling factor, then resize the sunglasses.
3. **Locate Eye Region (ROI):** Compute the top-left `(x1, y1)` and bottom-right `(x2, y2)` coordinates on the face image so the scaled lens centres align directly over the pupils.
4. **Separate Channels:** Split the resized sunglasses image into its 3-channel BGR colour component and 1-channel alpha mask.
5. **Apply Alpha Blending:** Normalise the alpha mask to a `[0.0, 1.0]` float range. Multiply the face's eye Region of Interest (ROI) by `(1 - mask)` and the sunglasses BGR channels by `mask`, then add them together to preserve lens semi-transparency.
6. **Composite and Display:** Replace the original eye ROI on a copy of the face image with the blended output and plot the original alongside the final result.

## Code:
```python
# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the Face Image
faceImage = cv2.imread('08.JPG')
plt.imshow(faceImage[:,:,::-1]);plt.title("Face")

faceImage.shape

#resized_faceImage.shape
faceImage.shape

# Load the Sunglass image with Alpha channel
# (http://pluspng.com/sunglass-png-1104.html)
glassPNG = cv2.imread('sunglass.png',-1)
plt.imshow(glassPNG[:,:,::-1]);plt.title("glassPNG")

# Crop the empty transparent border around the sunglasses (keeps the lenses round)
glassPNG = glassPNG[280:660, 40:1000]

# Pupil centres measured in 08.JPG (x, y)
leftEye  = np.array([452, 422.])
rightEye = np.array([660, 422.])
eyeMid   = (leftEye + rightEye) / 2
eyeDist  = np.linalg.norm(rightEye - leftEye)

# Lens centres inside the cropped sunglass image (midpoint, distance between lenses)
lensMid, lensDist = np.array([476., 189.]), 517.

# Scale the sunglasses so the lenses sit exactly over the eyes
scale   = eyeDist / lensDist
gh0, gw0 = glassPNG.shape[:2]
gw, gh   = int(round(gw0 * scale)), int(round(gh0 * scale))  # same aspect ratio, no stretching
glassPNG = cv2.resize(glassPNG, (gw, gh), interpolation=cv2.INTER_AREA)
print("image Dimension ={}".format(glassPNG.shape))

# Top-left corner of the eye region, so lens centres land on the pupils
x1 = int(round(eyeMid[0] - lensMid[0] * scale))
y1 = int(round(eyeMid[1] - lensMid[1] * scale))
x2, y2 = x1 + gw, y1 + gh
print("Eye region: rows {}:{}, cols {}:{}".format(y1, y2, x1, x2))

# Separate the Color and alpha channels
glassBGR = glassPNG[:,:,0:3]
glassMask1 = glassPNG[:,:,3]

# Display the images for clarity
plt.figure(figsize=[15,15])
plt.subplot(121);plt.imshow(glassBGR[:,:,::-1]);plt.title('Sunglass Color channels');
plt.subplot(122);plt.imshow(glassMask1,cmap='gray');plt.title('Sunglass Alpha channel');

# Make a copy
faceWithGlassesNaive = faceImage.copy()

# Replace the eye region with the sunglass image
faceWithGlassesNaive[y1:y2,x1:x2]=glassBGR

plt.imshow(faceWithGlassesNaive[...,::-1])

# Alpha channel as a float in [0,1]. Do NOT use np.uint8(mask/255): that turns every
# semi-transparent pixel (the lenses) into 0 and makes the lenses disappear.
glassMask = cv2.merge((glassMask1, glassMask1, glassMask1)).astype(np.float32) / 255.0

# Make a copy
faceWithGlassesArithmetic = faceImage.copy()

# Get the eye region from the face image
eyeROI = faceWithGlassesArithmetic[y1:y2, x1:x2].astype(np.float32)

# Use the mask to create the masked eye region
maskedEye = cv2.multiply(eyeROI, 1.0 - glassMask)

# Use the mask to create the masked sunglass region
maskedGlass = cv2.multiply(glassBGR.astype(np.float32), glassMask)

# Combine the Sunglass in the Eye Region to get the augmented image
eyeRoiFinal = np.clip(cv2.add(maskedEye, maskedGlass), 0, 255).astype(np.uint8)

# Display the intermediate results
plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(maskedEye.astype(np.uint8)[...,::-1]);plt.title("Masked Eye Region")
plt.subplot(132);plt.imshow(maskedGlass.astype(np.uint8)[...,::-1]);plt.title("Masked Sunglass Region")
plt.subplot(133);plt.imshow(eyeRoiFinal[...,::-1]);plt.title("Augmented Eye and Sunglass")

# Replace the eye ROI with the output from the previous section
faceWithGlassesArithmetic[y1:y2, x1:x2] = eyeRoiFinal

# Display the final result
plt.figure(figsize=[20,20]);
plt.subplot(121);plt.imshow(faceImage[:,:,::-1]); plt.title("Original Image");
plt.subplot(122);plt.imshow(faceWithGlassesArithmetic[:,:,::-1]); plt.title("With Sunglasses");
```
## Output:
<img width="582" height="470" alt="image" src="https://github.com/user-attachments/assets/a85e2433-8cbc-4643-832b-3d70fec3674e" />
<img width="832" height="476" alt="image" src="https://github.com/user-attachments/assets/ba570692-c839-4ace-af71-3c3d7ebd2b4d" />
<img width="845" height="208" alt="image" src="https://github.com/user-attachments/assets/e66ce26e-29f1-486a-8bc9-e25cd7ff134f" />
<img width="442" height="455" alt="image" src="https://github.com/user-attachments/assets/9af9db1a-97c6-495a-af13-a3b6597a80e0" />
<img width="851" height="172" alt="image" src="https://github.com/user-attachments/assets/ad702c77-62ee-4a7c-a950-e9c5b36b961a" />
<img width="857" height="533" alt="image" src="https://github.com/user-attachments/assets/d130fc73-17ef-4d06-9660-7907e67b5a00" />


## Result:
Thus To overlay a pair of sunglasses onto a passport-style face photograph using OpenCV in Python by scaling, aligning, and alpha-blending the images was verified successfully.


