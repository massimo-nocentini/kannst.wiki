# Recurrent Neural Networks

From https://en.wikipedia.org/wiki/Recurrent_neural_network:
>A recurrent neural network (RNN) is a class of artificial neural networks where connections between nodes form a directed graph along a temporal sequence. This allows it to exhibit temporal dynamic behavior. Derived from feedforward neural networks, RNNs can use their internal state (memory) to process variable length sequences of inputs. This makes them applicable to tasks such as unsegmented, connected handwriting recognition or speech recognition.
>
>The term “recurrent neural network” is used indiscriminately to refer to two broad classes of networks with a similar general structure, where one is finite impulse and the other is infinite impulse. Both classes of networks exhibit temporal dynamic behavior. A finite impulse recurrent network is a directed acyclic graph that can be unrolled and replaced with a strictly feedforward neural network, while an infinite impulse recurrent network is a directed cyclic graph that can not be unrolled.
>
>Both finite impulse and infinite impulse recurrent networks can have additional stored states, and the storage can be under direct control by the neural network. The storage can also be replaced by another network or graph, if that incorporates time delays or has feedback loops. Such controlled states are referred to as gated state or gated memory, and are part of long short-term memory networks (LSTMs) and gated recurrent units. This is also called Feedback Neural Network.

In particular, `kann` support the following variants:
- [Recursive neural networks](https://en.wikipedia.org/wiki/Recursive_neural_network) are a kind of deep neural network created by applying the same set of weights recursively over a structured input, to produce a structured prediction over variable-size input structures, or a scalar prediction on it, by traversing a given structure in topological order. RNNs have been successful, for instance, in learning sequence and tree structures in natural language processing, mainly phrase and sentence continuous representations based on word embedding. RNNs have first been introduced to learn distributed representations of structure, such as logical terms. Models and general frameworks have been developed in further works since the 1990s.
- [Long short-term memory (LSTM)](https://en.wikipedia.org/wiki/Long_short-term_memory) is an artificial recurrent neural network (RNN) architecture used in the field of deep learning. Unlike standard feedforward neural networks, LSTM has feedback connections. It can not only process single data points (such as images), but also entire sequences of data (such as speech or video). For example, LSTM is applicable to tasks such as unsegmented, connected handwriting recognition, speech recognition and anomaly detection in network traffic or IDS's (intrusion detection systems). A common LSTM unit is composed of a cell, an input gate, an output gate and a forget gate. The cell remembers values over arbitrary time intervals and the three gates regulate the flow of information into and out of the cell. LSTM networks are well-suited to classifying, processing and making predictions based on time series data, since there can be lags of unknown duration between important events in a time series. LSTMs were developed to deal with the vanishing gradient problem that can be encountered when training traditional RNNs. Relative insensitivity to gap length is an advantage of LSTM over RNNs, hidden Markov models and other sequence learning methods in numerous applications.
- [Gated recurrent units (GRUs)](https://en.wikipedia.org/wiki/Gated_recurrent_unit) are a gating mechanism in recurrent neural networks, introduced in 2014 by Kyunghyun Cho et al. The GRU is like a long short-term memory (LSTM) with forget gate but has fewer parameters than LSTM, as it lacks an output gate. GRU's performance on certain tasks of polyphonic music modeling and speech signal modeling was found to be similar to that of LSTM. GRUs have been shown to exhibit even better performance on certain smaller datasets.
However, as shown by Gail Weiss & Yoav Goldberg & Eran Yahav, the LSTM is "strictly stronger" than the GRU as it can easily perform unbounded counting, while the GRU cannot. That's why the GRU fails to learn simple languages that are learnable by the LSTM.

## `KANN_TextGen_Test` and `textgen.c`
The original authors implements in the source [`textgen.c`](https://github.com/massimo-nocentini/kann/blob/master/examples/textgen.c) a training that uses RNN, with GRUs in particular. The port of that code has been tricky and allows us to deepen our understanding of the library and of Pharo's uFFI framework at the same time.

The dataset consists of a corpus provided by a text file or a plain `String` object, for instance in the repository we ship both the reference one [`accelerando.txt`](https://github.com/massimo-nocentini/kannst/blob/master/data-and-models/kann-data/accelerando.txt) and the Dante's Divina Commedia chapters. 

We proceed top-down, here is the top train test case defined in the `KANN_TextGen_Test` class
```smalltalk
testTrain
    | kad_node_t tg |
    Libkann srand: 11.
    tg := self tg_data_t_Accelerando_small.
    kad_node_t := self
        network: self gruBlock
        input: tg n_char
        neurons: {64}
        dropout: 0 asFloat.
    kad_node_t
        withKANN: [ :kann_t | 
            | spec stats |
            "Build the spec for training"
            spec := KANN_TextGen_TrainingSpec new
                lr: 0.01;
                max_unroll: 70;
                burnin_length: 10;
                cs: 100;
                minibatch_size: 64;
                max_epoch: 4;
                grad_clip: 10 asFloat;
                batch_len: 1000000;
                n_threads: 1;
                yourself.

            "Train, really."
            stats := self
                train: kann_t
                tg_data_t: tg
                spec: spec
                saveToFilePath: self modelsPath / 'textgen-gru.kan'.

            "Assertions"
            self
                assert: (stats at: 1)
                    equals: (Array with: 1.8541372564217564 with: 50.73609620886982);
                assert: (stats at: 2)
                    equals: (Array with: 1.1122198435711077 with: 29.81066702432046);
                assert: (stats at: 3)
                    equals: (Array with: 0.7818368182161847 with: 20.293052575107296);
                assert: (stats at: 4)
                    equals: (Array with: 0.5892095999400503 with: 14.465084048640916) ]
```
which, on one hand, chooses GRUs among the messages
```smalltalk
gruBlock
	^ [ :t :n_h_neurons | t gru: n_h_neurons flag: self rnn_flag ]

lstmBlock
	^ [ :t :n_h_neurons | t lstm: n_h_neurons flag: self rnn_flag ]

rnnBlock
	^ [ :t :n_h_neurons | t rnn: n_h_neurons flag: self rnn_flag ]
```
on the other hand, it relies on (1) the message
```smalltalk
network: trainingBlock input: n_char neurons: aCollection dropout: dropout
    | input kad_node_t t1 |
    input := (Libkann inputLayer: n_char)
        ext_label: 100 update: false asBit;
        yourself.
    kad_node_t := (aCollection
        inject: input
        into:
            [ :t :n_h_neurons | (trainingBlock value: t value: n_h_neurons) dropout: dropout ])
        dense: n_char.

    "t1 is the inverse of temperature"
    t1 := (Libkann const_scalar: 1 asFloat)
        ext_label: -1 update: false asBit;
        yourself.
    kad_node_t := (kad_node_t mul: t1) softmax
        ext_flag: (Libkann constants at: #KANN_F_OUT) update: true asBit;
        yourself.
    t1 := (Libkautodiff feed: 1 feed: n_char)
        ext_flag: (Libkann constants at: #KANN_F_TRUTH) update: true asBit;
        yourself.
    ^ (kad_node_t ce_multi: t1)
        ext_flag: (Libkann constants at: #KANN_F_COST) update: true asBit;
        yourself
```
that builds the network topology; on (2) the message
```smalltalk
train: kann_t tg_data_t: tg spec: spec saveToFilePath: aPath x: x y: y r: r p: p
    "Unroll the network."

    ^ kann_t
        unroll: spec max_unroll
        with: [ :ua | 
            "Start the unrolled network and setup the connections with x and y."
            self
                unroll: ua
                spec: spec
                x: x
                y: y.

            "Allocate space in the external memory to use the same indexing strategy."
            tg data
                asExternalArrayOf: #int
                with: [ :dataFFIArray :handle :type | 
                    | trainingData pFirst prod |
                    "Some inits"
                    prod := spec max_unroll * spec cs.
                    pFirst := Array new: p size withAll: nil.

                    "Prepare the data for training, lots of them so pack into a single object."
                    trainingData := KANN_TextGen_TrainingData new
                        batch_len: (spec batch_len min: tg len);
                        step: spec minibatch_size * prod;
                        pFirst: pFirst;
                        dataFFIArray: dataFFIArray;
                        handle: handle;
                        type: type;
                        dataBaseOffset: tg len - 1 - prod;
                        ua: ua;
                        spec: spec;
                        size: tg n_char * spec minibatch_size;
                        diff: spec max_unroll - spec burnin_length;
                        yourself.

                    "Running over epochs"
                    (1 to: spec max_epoch)
                        collect: [ :epoch | 
                            | stats |
                            "One more level of delegation."
                            stats := self
                                train: ua
                                tg_data_t: tg
                                spec: spec
                                saveToFilePath: aPath
                                x: x
                                y: y
                                r: r
                                p: p
                                data: trainingData.

                            "Show the progress into the Transcript."
                            Transcript
                                traceCr:
                                    ('epoch: {1}; cost: {2} (class error: {3})'
                                        format:
                                            {epoch.
                                            stats first.
                                            stats second}).

                            "Finally, save the current model."
                            kann_t saveToFileNamed: aPath fullName.

                            "Return the tuple to collect stats."
                            stats ] ] ]
```
that unrolls the recurrent network and iterates over epochs; finally, on (3) the message
```smalltalk
train: ua tg_data_t: tg spec: spec saveToFilePath: aPath x: x y: y r: r p: p data: trainingData
    | cost tot ctot n_cerr |
    cost := 0 asFloat.
    tot := 0.
    ctot := 0.
    n_cerr := 0.

    "Start iterating by batches."
    1 to: trainingData batch_len by: trainingData step do: [ :i | 
        | pRows |
        "Compute the rows of the matrix p that have to be tails of `tg data`"
        pRows := self
            p: p
            first: trainingData pFirst
            array: trainingData dataFFIArray
            handle: trainingData handle
            type: trainingData type
            baseOffset: trainingData dataBaseOffset.

        "Update x values just for nodes that have a valid predecessor."
        ua nodes
            select: [ :kad_node_t | kad_node_t predecessor isNotNil ]
            thenDo: [ :kad_node_t | kad_node_t values atAllPut: 0 asFloat ].

        "Iterate again."
        1 to: spec cs do: [ :c | 
            "Cleanup both matrices x and y."
            self
                x: x
                atAllPut: 0 asFloat
                y: y
                asAllPut: 0 asFloat
                size: trainingData size.

            "Complex step."
            self
                x: x
                y: y
                p: p
                type: trainingData type
                firstColumn: trainingData pFirst
                isFirst: c = 1
                tg_data_t: tg
                size: trainingData size
                spec: spec.

            "Update costs and tots"
            cost := (ua cost: 0 grad: true asBit) * spec max_unroll
                * spec minibatch_size + cost.
            tot := (c > 1
                ifTrue: [ spec max_unroll ]
                ifFalse: [ trainingData diff ]) * spec minibatch_size + tot.
            ctot := ctot
                +
                    (spec minibatch_size
                        asExternalAddressOfType: #int
                        with: [ :intHandle | n_cerr := n_cerr + (ua class_error: intHandle) ]).

            "Grad clips"
            spec grad_clip > 0
                ifTrue: [ Libkann grad_clip: spec grad_clip n: r size g: ua g ].

            "Do one-step training"
            Libkann
                RMSprop: r size
                lr: spec lr
                vlr: ExternalAddress null
                decay: 0.9
                gradient: ua g
                variables: ua x
                memory: r getHandle ] ].

    "Finally return stats."
    ^ Array
        with: (cost / tot) asFloat
        with: (n_cerr / ctot * 100) asFloat
```
that eventually perform the training within a single epoch.