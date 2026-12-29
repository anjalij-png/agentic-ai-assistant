import time

from optimum.intel.openvino import OVStableDiffusionPipeline

MODEL_ID = "stabilityai/sd-turbo"

print("Loading SD-Turbo model...")

pipeline = OVStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    export=True,
    device="CPU",
)

print("Model loaded successfully.")

start = time.time()

image = pipeline(
    prompt="A beautiful mountain landscape with a lake and sunrise",
    height=512,
    width=512,
    num_inference_steps=1,
    guidance_scale=0.0,
).images[0]

image.save("test_generated.png")

print("Image generated successfully.")
print(f"Time taken: {time.time() - start:.2f} seconds")

pipeline.save_pretrained("./models/sd-turbo-openvino")

print("Optimized model saved successfully.")
