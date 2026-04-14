## NNs -> Neurons - layers - network

a neuron takes several numbers as input, multiplies each by weigh, adds them up,adds b(bias) and passes
the result through an activation function 

`output = activation( w₁x₁ + w₂x₂ + w₃x₃ + ... + wₙxₙ + b )`
     
     One neuron, useless alone -> one neuron, a single scalar output

## A layer 

stack of many neurons in parallel
each neuron same inputs, by different w , so detects different patterns

output of layer -> a vector, on number per neuron
one layer -> avector of the scalars each neuron produced with length the number of neurons 

## A network

stack of many layers sequentially
output of a layer - input of the next
info flows forward through the layers - raw pixel values go in --class probas go out | forward pass

*how does it learn?*

The weights start random
network - *makes prediction - compared to the correct answer via loss function, a number predicting how wrong the prediction was* that's a *forward pass*



*fully connnected* - every neuron in layer N receives every output from layer N-1, that's why *dense*

Fully connected

Input image (784 numbers)
        ↓  every pixel connects to every neuron
Layer 1 (256 neurons) → outputs vector of 256 numbers
        ↓  every number connects to every neuron
Layer 2 (128 neurons) → outputs vector of 128 numbers
        ↓  every number connects to every neuron
Layer 3 (4 neurons)   → outputs vector of 4 numbers
        ↓
[0.12, 0.87, 0.03, 0.45]  ← one score per class

## Why CNNs for images?

A standard fully connected nn treats every pixel as an independent input and connects it to every neuron
for a 28x28 - 784 inputs

*local connectivity*
instead of connecting every layer to every neuron, each neuron connects only to a small local patch(e.g 3x

*weight sharing* 
FILTER OR KERNEL -- the same set of weights applied to every position in the image
A filter detects a horizontal edge anywhere in the image with the same weights
the network does not have to relearn the same concept at every position

*Hierarchical features*
early layers detect simple things(edges, corners)
middle layers textres and shapes
deep layers complex structires like retinal layers, fluid pockets or drusen deposits


"*CNNs* - break the rule deliberately(each neuron only sees a local patch)



Cnns - for most of the data,data is not a vector , but a 3d block (channels x height x width)
the convolutional flter slide across this block locally, not globally
*only after Flatten() does it becoe a vector and only then do fully connected layers take over*

So, our CNN is 2 networks bolted together
1. a convolutional feature extractor tht preserves spatial structure
 followed by 
2. a fully connected classifier that makes the final decision(after Flatten())

Input image (1 × 28 × 28)         ← not a vector, a 2D grid
        ↓  32 filters slide across the image locally
Conv Block 1 → (32 × 28 × 28)     ← not a vector, 32 feature maps
        ↓  MaxPool cuts spatial size in half
         → (32 × 14 × 14)
        ↓  64 filters slide across locally
Conv Block 2 → (64 × 14 × 14)     ← still 2D feature maps
        ↓  MaxPool
         → (64 × 7 × 7)
        ↓  128 filters slide across locally
Conv Block 3 → (128 × 7 × 7)      ← still 2D feature maps
        ↓  MaxPool
         → (128 × 3 × 3)
        ↓  Flatten — HERE is where it becomes a vector
         → (1152,)                 ← now a vector for the first time
        ↓  fully connected layer
         → (256,)
        ↓  fully connected layer
         → (4,)
        ↓
[0.12, 0.87, 0.03, 0.45]          ← one score per class

* the convolution operation*

A conv Filter is a small matrix of learnable weights , let's say 3x3
It slides across the input image one position at a time
At each position it computes the dot product between the filter weights 
When it has slid across the whole image -> the collection of output nums forms a new 2D map , *feature map*

e.g idf a filter has learnt to detect vertical edges, the feature map will have high values where tjey exist 
and low everywhere else
our case:

1 input channel - grayscale 
32 different 3x3 filters
32 output feature maps
network learns 288 filter weights independently
padding = 1 adds a border of zeros around the imagebefore applying filter

`nn.Conv2d(1, 32, 3, padding=1)`

## Model architecture layer by layer 

```class OCTClassifier(nn.Module):
    def __init__(self, num_classes=4, image_size=28):
    ```

### features section - 3 conv blocks

`
self.features = nn.Sequential(
    nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
    nn.ReLU(inplace=True), nn.MaxPool2d(2),

    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
    nn.ReLU(inplace=True), nn.MaxPool2d(2),

    nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
    nn.ReLU(inplace=True), nn.MaxPool2d(2),
)
`

*batch - small group of images processed together* instead of feeding all the images at once, we split into 64 batches, so not 97000 images
in memory simultaneously
if one img at a time - extremely noisy -may push the weights in wild direction

### Conv2d(1,32,3,padding=1)

Input shape : (batch,1,28,28)

32 different 3x3 filters
Each filter slides across the 28x28 image(with padding=1 so it stays 28x28)