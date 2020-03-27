# Multi Layer Perceptrons

The network topology is built in the message
```smalltalk
network: x target: y
	^ ({64 . 64 . 64 . 64}
		inject: (Libkann inputLayer: x n_col)
		into: [ :t :n_h_neurons | (t dense: n_h_neurons) relu dropout: 0 asFloat ])
		cost: y n_col
		type: (Libkann constants at: #KANN_C_CEB)
```
and trained with
```smalltalk
test_MNISTDataset_TrainAndSave
	self
		onMNISTDataset_build: [ :x :y | self network: x target: y ]
		train: [ :kann_t :x :y | 
			kann_t
				trainFNN1: 0.001
				miniSize: 64
				maxEpoch: 50
				maxDropStreak: 10
				fracVal: 0.1
				n: x n_row
				x: x x
				y: y x ]
		save: self mlpModelPath fullName
```

The evaluation of
```smalltalk
KANN_MLP_Test new test_MNISTDataset_LoadAndApply .
```
stops at the break point shown in

![](https://github.com/massimo-nocentini/kannst/blob/master/images/MLP-accuracy.png)

so the network does 220 mistakes out of 10000 with a ratio of 0.978%.