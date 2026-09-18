from segmentation.predict_unet import segment_image

# Give any sample image path
input_image = "static/uploads/crossroads.jpg"

output = segment_image(input_image)

print("Output saved at:", output)