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

We proceed top-down, here is the top train test case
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