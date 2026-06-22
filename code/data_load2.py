import matplotlib.pyplot as plt

import os
import kagglehub

# Set the custom dataset saver path (cache directory)
os.environ["KAGGLEHUB_CACHE"] = r"D:\dataset_cache"

dataset = kagglehub.dataset_download(
    "divg07/casia-20-image-tampering-detection-dataset"
)

print(dataset)



sample = dataset["train"][0]
print(sample.keys())


print("Label_A:", sample["Label_A"])
print("Label_B:", sample["Label_B"])

img = sample["Image"]

plt.imshow(img)
plt.axis("off")
plt.show()

print("Caption:", sample["Caption"])