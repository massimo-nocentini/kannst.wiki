# KANNst

This repository aims to provide bindings to the [KANN library](https://github.com/massimo-nocentini/kann) for the Pharo dialect of Smalltalk. <br>
In the meanwhile, it allows us to learn and practice with Pharo's [uFFI](https://github.com/pharo-project/pharo/tree/Pharo9.0/src/UnifiedFFI) framework.

## TOC

- [MNIST Dataset](https://github.com/massimo-nocentini/kannst/wiki/MNIST-Dataset)
- Neural Networks
  - [Multi Layer Perceptrons](https://github.com/massimo-nocentini/kannst/wiki/MLP)
  - [Auto Encoders](https://github.com/massimo-nocentini/kannst/wiki/AE)
  - [Variational Auto Encoders](https://github.com/massimo-nocentini/kannst/wiki/VAE)
  - [Convolutional Neural Networks](https://github.com/massimo-nocentini/kannst/wiki/CNN)
  - [Recurrent Neural Networks](https://github.com/massimo-nocentini/kannst/wiki/RNN) 
- [Pharo's uFFI framework](https://github.com/massimo-nocentini/kannst/wiki/uFFI)
- [Visualizations](https://github.com/massimo-nocentini/kannst/wiki/Visualizations)
- [Other minimalistic libraries](https://github.com/massimo-nocentini/kannst/wiki/Other-minimalistic-libraries)

## Acknowledgements 

We would like to thank
-  [@attractivechaos](https://github.com/attractivechaos) for the nice work that gives us the opportunity to learn and to port this beautiful piece of code to the Smalltalk community.
- Richard Uttner and [Schmidt](http://neu.bauing-schmidt.de/) for the generous support and help.
- prof [@maggesi](https://github.com/maggesi), prof [Giovanni Maria Marchetti](https://local.disia.unifi.it/gmm/)  and [@abmancini](https://github.com/abmancini) for  scientific support and friendship.

## A glimpse of `kannst`

The [first example](https://github.com/attractivechaos/kann#a-tour-of-basic-kann-apis) that the original authors gave with the C code
```c
kann_t *ann;
kad_node_t *t;
t = kann_layer_input(784); // for MNIST
t = kad_relu(kann_layer_dense(t, 64)); // a 64-neuron hidden layer with ReLU activation
t = kann_layer_cost(t, 10, KANN_C_CEM); // softmax output + multi-class cross-entropy cost
ann = kann_new(t, 0);                   // compile the network and collate variables
int n;     // number of training samples
float **x; // model input, of size n * 784
float **y; // model output, of size n * 10
// fill in x and y here and then call:
kann_train_fnn1(ann, 0.001f, 64, 25, 10, 0.1f, n, x, y);
float *x;       // of size 784
const float *y; // this will point to an array of size 10
// fill in x here and then call:
y = kann_apply1(ann, x);
```
can be fully reproduced in Smalltalk with
```smalltalk
testHomeMLP_SingleLayer
  "Load the features of the train set."

  Libkann_data
    readFromFileNamed: (self dataPath / 'mnist-train-x.knd.gz') fullName
    with: [ :x | 
      "Then load the targets of the train set."
      Libkann_data
        readFromFileNamed: (self dataPath / 'mnist-train-y.knd.gz') fullName
        with: [ :y | 
          | kad_node_t |
          "Check that dimensions match."
          self assert: x n_row equals: y n_row.

          "Compose the network topology, 1 hidden layer of 64 neurons, simply."
          kad_node_t := ((Libkann inputLayer: x n_col) dense: 64) relu
            cost: y n_col
            type: (Libkann constants at: #KANN_C_CEM).

          "Build the network object cleaning up C heap memory after ourselves."
          kad_node_t
            withKANN: [ :kann_t | 
              "Train the network."
              kann_t
                trainFNN1: 0.001
                miniSize: 64
                maxEpoch: 25
                maxDropStreak: 10
                fracVal: 0.1
                n: x n_row
                x: x x
                y: y x.

              "Save the model to be loaded for further applications."
              kann_t saveToFileNamed: self mlpModelPath fullName.

              "Then switch to prediction."
              kann_t switchToPrediction.

              "Load the train set."
              Libkann_data
                readFromFileNamed: (self dataPath / 'mnist-test-x.knd.gz') fullName
                with: [ :xx | 
                  | predictions |
                  "Ensure dimensions match."
                  self assert: kann_t dimIn equals: x n_col.

                  "Load the test observations"
                  predictions := xx x_rows
                    collect: [ :aFloatAddress | 
                      | handle |
                      "Apply the network."
                      handle := kann_t apply1: aFloatAddress.

                      "and return the array with probabilities"
                      handle asArrayOf: #float size: kann_t dimOut ].

                  "Load the validation set."
                  Libkann_data
                    readFromFileNamed: (self dataPath / 'mnist-test-y.knd.gz') fullName
                    with: [ :yy | 
                      | P indicators contents trues falses |
                      P := predictions
                        collect: [ :each | 
                          | argMax |
                          argMax := each
                            argOpt: [ :f :opt | f > opt ]
                            init: Float negativeInfinity.
                          (Array new: yy n_col withAll: 0)
                            at: argMax put: 1;
                            yourself ].

                      "Build the indicators of correct predictions."
                      indicators := (yy xValue collect: #truncated)
                        with: P
                        collect: [ :target :predicted | target = predicted ].

                      "Check precision."
                      contents := indicators asBag valuesAndCounts.
                      trues := contents at: true.
                      falses := contents at: false.
                      self assert: (trues / (trues + falses)) asFloat > 0.95 ] ] ] ] ]

```
It runs by passing the assert and produces the following log to the `stdout`
```
epoch: 1; training cost: 0.374965 (class error: 10.25%); validation cost: 0.241097 (class error: 6.70%)
epoch: 2; training cost: 0.195509 (class error: 5.53%); validation cost: 0.180208 (class error: 5.37%)
epoch: 3; training cost: 0.145717 (class error: 4.21%); validation cost: 0.147677 (class error: 4.48%)
epoch: 4; training cost: 0.116125 (class error: 3.36%); validation cost: 0.125773 (class error: 3.83%)
epoch: 5; training cost: 0.0974049 (class error: 2.84%); validation cost: 0.106728 (class error: 3.13%)
epoch: 6; training cost: 0.0840599 (class error: 2.48%); validation cost: 0.104145 (class error: 3.10%)
epoch: 7; training cost: 0.0737451 (class error: 2.12%); validation cost: 0.114032 (class error: 3.47%)
epoch: 8; training cost: 0.0664143 (class error: 1.93%); validation cost: 0.101128 (class error: 2.95%)
epoch: 9; training cost: 0.0596698 (class error: 1.74%); validation cost: 0.0964567 (class error: 2.80%)
epoch: 10; training cost: 0.0538901 (class error: 1.60%); validation cost: 0.0949659 (class error: 2.60%)
epoch: 11; training cost: 0.0494715 (class error: 1.39%); validation cost: 0.0936304 (class error: 2.73%)
epoch: 12; training cost: 0.0444306 (class error: 1.27%); validation cost: 0.0909162 (class error: 2.65%)
epoch: 13; training cost: 0.0410323 (class error: 1.17%); validation cost: 0.0921698 (class error: 2.68%)
epoch: 14; training cost: 0.0373451 (class error: 1.06%); validation cost: 0.0981715 (class error: 2.87%)
epoch: 15; training cost: 0.034532 (class error: 1.00%); validation cost: 0.0999935 (class error: 2.68%)
epoch: 16; training cost: 0.031679 (class error: 0.89%); validation cost: 0.0944628 (class error: 2.48%)
epoch: 17; training cost: 0.029815 (class error: 0.86%); validation cost: 0.0947634 (class error: 2.38%)
epoch: 18; training cost: 0.0266928 (class error: 0.69%); validation cost: 0.0980158 (class error: 2.68%)
epoch: 19; training cost: 0.0248154 (class error: 0.68%); validation cost: 0.0947033 (class error: 2.53%)
epoch: 20; training cost: 0.0228724 (class error: 0.61%); validation cost: 0.100038 (class error: 2.60%)
epoch: 21; training cost: 0.0211584 (class error: 0.53%); validation cost: 0.101868 (class error: 2.60%)
epoch: 22; training cost: 0.0199661 (class error: 0.54%); validation cost: 0.10359 (class error: 2.60%)
```
and inspecting from Smalltalk we shows a backward tree visualization of the network
![](https://github.com/massimo-nocentini/kannst/blob/master/images/mlp-home-backward-tree.png)
and a graphical one using Roassal
![](https://github.com/massimo-nocentini/kannst/blob/master/images/mlp-home-graph.png)