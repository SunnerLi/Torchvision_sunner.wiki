# Torchvision_sunner

Normalize
---
The normalize method is shown in following:
```python
dataset = sunnerData.ImageDataset(
    root_list = ['./waiting_for_you_dataset/real_world', './waiting_for_you_dataset/wait'],
    transform = transforms.Compose([
        sunnertransforms.Rescale((160, 320)),
        sunnertransforms.ToTensor(),

        # BHWC -> BCHW
        sunnertransforms.Transpose(sunnertransforms.BHWC2BCHW),
        sunnertransforms.Normalize([127., 127., 127.], [127., 127., 127.])
    ]) 
)
```

The Z normalization is also supported in default! Just don't give any parameter.
```python
# Assume the range of original distribution is [0, 255]
sunnertransforms.Normalize(     # The range will squeeze in [-1.007, 1.007]
          [127., 127., 127.], [127., 127., 127.]
)   
sunnertransforms.Normalize()    # The range will squeeze in [-1, 1]
```

You can also un-normalize the image:
```python
batch_img = sunnertransforms.tensor2Numpy(batch_img, transform = transforms.Compose([
    sunnertransforms.UnNormalize(),     # usual unnormalization
    sunnertransforms.Transpose(sunnertransforms.BCHW2BHWC),
]))
```