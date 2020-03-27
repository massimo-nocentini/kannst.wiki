# Convolutional Neural Networks

The network topology is built in the message
```smalltalk
network: x target: y
	| t n_h_flt dropout n_h_fc |
	"Setting up some parameters"
	n_h_flt := 32.
	dropout := 0.2.
	n_h_fc := 128.

	"Network topology"
	t := Libkautodiff
		feed: 1
		feed: 1
		feed: 28
		feed: 28.
	t ext_flag: (Libkann constants at: #KANN_F_IN) update: true asBit.
	t := (t
		conv2d: n_h_flt
		rows: 3
		cols: 3
		row_stride: 1
		col_stride: 1
		row_pad: 0
		col_pad: 0) relu.
	t := (t
		conv2d: n_h_flt
		rows: 3
		cols: 3
		row_stride: 1
		col_stride: 1
		row_pad: 0
		col_pad: 0) relu.
	t := t
		max2d: 2
		width: 2
		row_stride: 2
		col_stride: 2
		row_pad: 0
		col_pad: 0.
	^ (((t dropout: dropout) dense: n_h_fc) relu dropout: dropout)
		cost: y n_col
		type: (Libkann constants at: #KANN_C_CEB)
```
and trained with
```smalltalk
test_MNISTDataset_TrainAndSave_withCallback
	self
		onMNISTDataset_build: [ :x :y | self network: x target: y ]
		train: [ :kann_t :x :y | 
			| epochs title stream |
			stream := Array new writeStream.
			epochs := 50.
			title := 'MLP training on MNIST data: '.

			"Start progressing"
			UIManager default
				displayProgress: title
				from: 1
				to: epochs
				during: [ :bar | 
					| handler |
					handler := LibkannTrainFNN1Handler new
						job: bar;
						title: title;
						stream: stream;
						ffiClosure.

					"Train the network."
					(kann_t mt: 20 maxBatchSize: 64)
						trainFNN1: 0.001
						miniSize: 64
						maxEpoch: epochs
						maxDropStreak: 10
						fracVal: 0.1
						n: x n_row
						x: x x
						y: y x
						with: handler ].

			"Return stats."
			stream contents ]
		save: self mlpModelPath fullName
```

The evaluation of
```smalltalk
KANN_CNN_Test new test_MNISTDataset_LoadAndApply .
```
stops at the break point shown in

![](https://github.com/massimo-nocentini/kannst/blob/master/images/CNN-accuracy.png)

so the network does 85 mistakes out of 10000 with a ratio of 0.9915%.