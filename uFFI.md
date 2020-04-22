# Pharo's uFFI
This page collects our experience about the bindings toward the [C `kann` library](https://github.com/massimo-nocentini/kann) and Pharo via its [uFFI](https://github.com/pharo-project/pharo/tree/Pharo9.0/src/UnifiedFFI) framework described in its own [booklet](http://books.pharo.org/booklet-uffi/). It should be read as an unordered sequence of attempts that taken as a whole allows us to use that nice library within a Smalltalk image, that's it.

We record our observations, tested running an image with the branch [Pharo 8.0](https://github.com/pharo-project/pharo/tree/Pharo8.0) loaded, in quote blocks to differentiate them from the main text flow.

The target C library provides functions that manipulate two structures, `kann_t` and `kad_node_t` respectively, that we are going to describe. Finally, we show how arrays allocated externally in the C heap can be used successful to call-out a function for step-wise training observing side-effects reflected on a change of state in those arrays.

## The `kann_t` structure
The original [`kann_t` C structure](https://github.com/massimo-nocentini/kann/blob/master/kann.h#L48) is defined as 
```c
typedef struct {
	int n;            /* number of nodes in the computational graph */
	kad_node_t **v;   /* list of nodes */
	float *x, *g, *c; /* collated variable values, gradients and constant values */
	void *mt;         /* auxiliary data for multi-threading; NULL if multi-threading disabled */
} kann_t;
```

and coded in Smalltalk with the `FFIStructure` subclass
```smalltalk
FFIStructure subclass: #KANN_t
	instanceVariableNames: ''
	classVariableNames: 'OFFSET_C OFFSET_G OFFSET_MT OFFSET_N OFFSET_V OFFSET_X'
	package: 'KANN-uFFI'
```

On its class side we introduce the descriptive message

```smalltalk
KANN_t class>>fieldsDesc 
^ #(
	int n;            
	void *v;   
	void *x;
	void *g;
	void *c; 
	void *mt;  
)
```
that is further sent by
```smalltalk
KANN_t rebuildFieldAccessors .
```
to populate the external structure with the corresponding fields.

>__Observation 1.__ Even though `x`, `g` and `c` are pointers to float, in the Smalltalk definition we have to use `void *` as their types otherwise the uFFI framework yields just a single `float` when we send the corresponding messages `KANN_t>>#x`, `KANN_t>>#g` and `KANN_t>>#c`, respectively. That arises from the need to bind the C function
>```c
>const float *kann_apply1(kann_t *a, float *x);
>```
>with
>```smalltalk
>KANN_t>>apply1: x
>	^ self
>		ffiCall: #(void * kann_apply1 #(KANN_t * self , void * x))
>		library: Libkann
>```
>that would produce a floating point error dumped in the stdout if bound with
>```smalltalk
>KANN_t>>apply1: x
>	^ self
>		ffiCall: #(void * kann_apply1 #(KANN_t * self , float * x))
>		library: Libkann
>```

> __Observation 2.__ On one hand, the management of double pointers, such as `kad_node_t **v`, might be fixed because the addresses returned by sending the auto-generated message
>```smalltalk
>KANN_t>v
>	"This method was automatically generated"
>	^ExternalData fromHandle: (handle pointerAt: OFFSET_V) type: ExternalType void asPointerType
>```
>are different from those returned by binding the accessor function
>```c
>kad_node_t  **kann_accessor_v(const kann_t *a);
>```
>with
>```smalltalk
>KANN_t>accessor_v
>	^ self
>		ffiCall: #(void * kann_accessor_v #(KANN_t * self))
>		library: Libkann
>```
> On the other hand, the field `int n;` seems to be handled correctly by the corresponding auto-generated field; by the way, the structure `kann_t` declare scalar fields at the beginning and don't mix them with pointer fields, we will compare that arrangement against the structure `kad_node_t` that mixes them in a later observation.

According to the previous observation, we provide the auxiliary message
```smalltalk
KANN_t>nodes
	| nodes |
	"First build the array of pointers to KAD_node_t structures."
	nodes := self accessor_v
		asArrayOf: #'KAD_node_t *'
		size: self accessor_n.

	"Then promote them as first class Smalltalk object"
	^ nodes
		collect: [ :externalAddress | KAD_node_t fromHandle: externalAddress ]
```
that builds a collection of `KAD_node_t` first class objects, where
```smalltalk
ExternalData>asArrayOf: aType size: size
	^ self getHandle asArrayOf: aType size: size

ExternalAddress>asArrayOf: aType size: size
	^ self readArrayOf: aType until: [ :a :j | j > size ]
```
With such message we can record __Observation 2__ in the following test case
```smalltalk
testKANN_t_structureFieldAccessors
	Libkann
		loadFromFileNamed: (self modelsPath / 'mlp.kan') fullName
		with: [ :kann_t | 
			| uFFInodes |
			"First of all, the number of nodes in the computational graph should be preserved."
			self assert: kann_t n equals: kann_t accessor_n.

			"By uFFI, the construction is similar to the one coded in `kann_t nodes`
			except that here we use `kann_t v` and `kann_t n` instead of the corresponding
			`kann_t accessor_v` and `kann_t accessor_n`."
			uFFInodes := (kann_t v asArrayOf: #'KAD_node_t *' size: kann_t n)
				collect: [ :externalAddress | KAD_node_t fromHandle: externalAddress ].

			"Even if the number of children equals in those two collections"
			self
				assert: (kann_t nodes collect: [ :node | node accessor_n_child ])
				equals: (uFFInodes collect: [ :node | node n_child ]).

			"The double pointers kad_node_t->child are different."
			self
				deny: (kann_t nodes collect: [ :node | node accessor_child getHandle ])
				equals: (uFFInodes collect: [ :node | node child getHandle ]).

			"Hard debug"
			self halt ]
```

## The `kad_node_t` structure

The original [`kad_node_t` C structure](https://github.com/massimo-nocentini/kann/blob/master/kautodiff.h#L67) is defined as 

```c
/* a node in the computational graph */
typedef struct kad_node_t {
	uint8_t     n_d;            /* number of dimensions; no larger than KAD_MAX_DIM */
	uint8_t     flag;           /* type of the node; see KAD_F_* for valid flags */
	uint16_t    op;             /* operator; kad_op_list[op] is the actual function */
	int32_t     n_child;        /* number of operands/child nodes */
	int32_t     tmp;            /* temporary field; MUST BE zero before calling kad_compile() */
	int32_t     ptr_size;       /* size of ptr below */
	int32_t     d[KAD_MAX_DIM]; /* dimensions */
	int32_t     ext_label;      /* labels for external uses (not modified by the kad_* APIs) */
	uint32_t    ext_flag;       /* flags for external uses (not modified by the kad_* APIs) */
	float      *x;              /* value; allocated for internal nodes */
	float      *g;              /* gradient; allocated for internal nodes */
	void       *ptr;            /* for special operators that need additional parameters (e.g. conv2d) */
	void       *gtmp;           /* temporary data generated at the forward pass but used at the backward pass */
	struct kad_node_t **child;  /* operands/child nodes */
	struct kad_node_t  *pre;    /* usually NULL; only used for RNN */
} kad_node_t, *kad_node_p;
```

and coded in Smalltalk with the `FFIStructure` subclass
```smalltalk
FFIStructure subclass: #KAD_node_t
	instanceVariableNames: ''
	classVariableNames: 'OFFSET_CHILD OFFSET_D OFFSET_EXT_FLAG OFFSET_EXT_LABEL OFFSET_FLAG OFFSET_G OFFSET_GTMP OFFSET_N_CHILD OFFSET_N_D OFFSET_OP OFFSET_PRE OFFSET_PTR OFFSET_PTR_SIZE OFFSET_TMP OFFSET_X'
	package: 'KANN-uFFI'
```

On its class side we introduce the descriptive message
```smalltalk
KAD_node_t>>fieldsDesc 
^ #(
	uint8     n_d;            
	uint8     flag;       
	uint16    op;         
	int       n_child;    
	int       tmp;        
	int       ptr_size;   
	void     *d;
	int       ext_label;     
	uint   	  ext_flag;      
	void     *x;             
	void     *g;             
	void     *ptr;           
	void     *gtmp;       
	void 	 *child; 
	void	 *pre;   
)
```
that is further sent by
```smalltalk
KAD_node_t rebuildFieldAccessors .
```
to populate the external structure with the corresponding fields.

This structure declares a "recursive"  double pointer `kad_node_t **child;` that we translate with the simpler `	void *child;`; in fact, we are interested in maintaining the pointer to thinking of it as an `Array` and not as just one `KAD_node_t` object. The same issue as pointed out in __Observation 2__ presents again here, in fact the auxiliary message
```smalltalk
KAD_node_t>children
	| children |
	children := self accessor_child
		asArrayOf: #'KAD_node_t *'
		size: self accessor_n_child.
	^ children collect: [ :h | self class fromHandle: h ]
```
to work correctly needs the two bindings
```smalltalk
KAD_node_t>accessor_child
	"operands/child nodes"

	^ self
		ffiCall: #(void * kad_accessor_child #(KAD_node_t * self))
		library: Libkautodiff

KAD_node_t>accessor_n_child
	"number of operands/child nodes"

	^ self
		ffiCall: #(int32 kad_accessor_n_child #(KAD_node_t * self))
		library: Libkautodiff
```
of the C functions
```c
kad_node_t **kad_accessor_child(kad_node_t *a);
int32_t   kad_accessor_n_child(kad_node_t *a);
```
respectively. That message allows us to visualize a multi-layer perceptron network with 4 hidden layers using a  Roassal view
![](https://github.com/massimo-nocentini/kannst/blob/master/images/mlp-4h_layers.png)
more of them are reported in the [Visualizations](https://github.com/massimo-nocentini/kannst/wiki/Visualizations) page.

>__Observation 3.__ Also the pointer `kad_node_t *pre;` isn't managed correctly because the handle returned by the auto-generated accessor `KAD_node_t>>#pre` differs from the one returned by the binder `KAD_node_t>>pre`; the latter allows us to code the utility message
>```smalltalk
>KAD_node_t>predecessor
>	| aHandle |
>	aHandle := self accessor_pre getHandle.
>	^ aHandle isNull
>		ifTrue: [ nil ]
>		ifFalse: [ self class fromHandle: aHandle ]
>```
>to catch the current issue in the following test case (discard the details about neural networks at a first reading)
>```smalltalk
>testKad_node_t_accessor_pre
>	| kad_node_t tg |
>	tg := self tg_data_t_Accelerando.
>	kad_node_t := self
>		network: self gruBlock
>		input: tg n_char
>		neurons: {160 . 160 . 160}
>		dropout: 0 asFloat.
>	kad_node_t
>		withKANN: [ :kann_t | 
>			self assert: kann_t dimIn equals: tg n_char.
>			self
>				deny:
>					((kann_t nodes
>						collect: [ :t | t pre getHandle = t accessor_pre getHandle ])
>						allSatisfy: [ :shouldBeTrue | shouldBeTrue ]) ]
>```

## About `FFIArray`
Despite the library provides the API function
```c
int kann_train_fnn1(kann_t *ann, float lr, int mini_size, int max_epoch, 
                    int max_drop_streak, float frac_val, int n, float **_x, float **_y);
```
that takes care of training the network `ann`, given the train set of features `_x` and targets `_y`, for networks that have a more complex topology (such as recurrent ones) sometimes it is necessary to perform each training step manually. The library function that allows us to do so is the following
```c
void kann_RMSprop(int n, float h0, const float *h, float decay, 
                  const float *g, float *t, float *r);
```
therefore we need to manually allocate arrays in the external C heap using `FFIArray` class message
```smalltalk
FFIArray class>>externalNewTypeOf: aTypeName size: elements with: aBlock
	| array |
	array := self externalNewType: aTypeName size: elements.
	^ [ aBlock value: array ]
		ensure: [ array free ]
```
That message is used to allocate the block arguments `r`, `x`, `y` and `shuf` of correct types to code our step-wise training message
```smalltalk
train: kann_t data: bit_data_t lr: lr mini_size: mini_size max_epoch: max_epoch n_threads: n_threads
	| n_var |
	n_var := kann_t size_var.
	self
		train: kann_t
		data: bit_data_t
		mini_size: mini_size
		withArraysDo: [ :r :x :y :shuf | 
			| ua best_cost |
			"Some init"
			best_cost := Float infinity.

			"Unroll the RNN"
			ua := self
				unroll: kann_t
				data: bit_data_t
				mini_size: mini_size
				n_threads: n_threads
				x: x
				y: y.

			"Loops."
			1 to: max_epoch do: [ :epoch | 
				| cost tot |
				tot := 0.
				cost := 0 asFloat.
				0 to: bit_data_t n - mini_size - 1 by: mini_size do: [ :j | 
					
					"Update x and y matrices."
					self
						index: j
						data: bit_data_t
						mini_size: mini_size
						shuffle: shuf
						x: x
						y: y.

					"some increments."
					cost := (ua cost: 0 grad: 1) * bit_data_t ulen * mini_size + cost.
					tot := bit_data_t ulen * mini_size + tot.

					"RMS propogation."
					Libkann
						RMSprop: n_var
						lr: lr
						vlr: ExternalAddress null
						decay: 0.9
						gradient: ua g
						variables: ua x
						memory: r getHandle ].

				"update the best cost and save the model in case of a new record."
				cost < best_cost
					ifTrue: [ best_cost := cost.
						kann_t saveToFileNamed: self rnnModelPath fullName.
						Transcript traceCr: 'model saved' ].

				"simple debug, sostitute it with the progress bar."
				Transcript
					traceCr:
						('epoch: {1}; cost: {2}'
							format:
								{epoch.
								(cost / tot)}) ] ]
```
>__Observation 4.__ The externally allocated arrays in the C heap are correctly managed and we reference them correctly sending the selector `#getHandle` as in the following message
>```smalltalk
>unroll: kann_t data: bit_data_t mini_size: mini_size n_threads: n_threads x: x y: y
>	^ (kann_t unroll: bit_data_t ulen)
>		set_batch_size: mini_size;
>		mt: n_threads maxBatchSize: mini_size;
>		feed_bind: (Libkann constants at: #KANN_F_IN)
>			label: 0
>			arrays: x getHandle;
>		feed_bind: (Libkann constants at: #KANN_F_TRUTH)
>			label: 0
>			arrays: y getHandle;
>		switchToTraining;
>		yourself
>```
>that couple the unrolled recurrent network `(kann_t unroll: bit_data_t ulen)` to both arrays `x` and `y`  because of the message send `#feed_bind:label:arrays:`. We are now free to manipulate those arrays independently as done in the following message
>```smalltalk
>index: j data: bit_data_t mini_size: mini_size shuffle: shuf x: x y: y
>	0 to: bit_data_t ulen - 1 do: [ :k | 
>		0 to: mini_size - 1 do: [ :b | 
>			| s array |
>			s := shuf at: j + b + 1.
>			array := FFIArray
>				fromHandle: (x at: k + 1) getHandle
>				type: #float
>				size: mini_size * bit_data_t n_in.
>			1 to: bit_data_t n_in do: [ :i | 
>				| aFloat |
>				aFloat := ((bit_data_t x at: s * bit_data_t n_in + i) >> k & 1)
>					asFloat.
>				array at: b * bit_data_t n_in + i put: aFloat ].
>			(FFIArray
>				fromHandle: (y at: k + 1) getHandle
>				type: #float
>				size: mini_size * 2)
>				at: b * 2 + 1 put: 0 asFloat;
>				at: b * 2 + 2 put: 0 asFloat;
>				at: b * 2 + ((bit_data_t y at: s + 1) >> k & 1) + 1
>					put: 1 asFloat ] ]
>```
>and the network object still have a valid reference to them in order to perform the training step.

### Getting an external pointer to an object
Although the uFFI framework defines the messages
```smalltalk
Object>pointer
	"Answers a pointer to me (see overrides for implementations)"
	self error: 'You cannot get a pointer to me.'

Integer>pointer 
	"Floats in Pharo are 64bits (8 bytes) and that correspond directly with a double on C.
	 So 'default' behaviour will be to address it as a double (float is also available in case is 
	 needed)"
	^ self pointerDouble

Float>pointer 
	^ (ByteArray new: FFIExternalType pointerSize)
		unsignedLongAt: 1 put: self;
		yourself

ExternalAddress>pointer
	^ (ExternalAddress allocate: self size)
		pointerAt: 1 put: self;
		yourself

FFIStructure>pointer
	self getHandle isExternalAddress 
		ifFalse: [ self error: 'Structures need to be moved to external memory space before passing them as pointers.' ].
	^ self getHandle pointer
```
we introduce the extension message
```smalltalk
Object>asExternalAddressOfType: aTypeName with: aBlock
	^ FFIArray
		externalNewTypeOf: aTypeName
		size: 1
		with: [ :anArray | 
			anArray at: 1 put: self.
			aBlock value: anArray getHandle.
			anArray at: 1 ]
```
in order to successfully evaluate
```smalltalk
ctot := ctot +
  (spec minibatch_size
     asExternalAddressOfType: #int
     with: [ :intHandle | n_cerr := n_cerr + (ua class_error: intHandle) ]).
```
where the message
```smalltalk
KANN_t>class_error: base
	^ self
		ffiCall: #(int kann_class_error #(const KANN_t * self , void * base))
		library: Libkann
```
binds the C function
```c
int kann_class_error(const kann_t *ann, int *base);
```
