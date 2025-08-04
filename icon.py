import cv2


image = cv2.imread('model_masquerade_icon.jpeg')


scale_percent = 12.5


width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)


dim = (width, height)
resized_image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)


cv2.imshow('Original Image', image)
cv2.imshow('Resized Image', resized_image)


cv2.imwrite('resized_image.jpg', resized_image)


cv2.waitKey(0)
cv2.destroyAllWindows()
