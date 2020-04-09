# Pharo's uFFI
This page collects our experience about the bindings toward the [C `kann` library](https://github.com/massimo-nocentini/kann) and Pharo via its [uFFI](https://github.com/pharo-project/pharo/tree/Pharo9.0/src/UnifiedFFI) framework. It should be read as an unordered sequence of attempts that taken as a whole allows us to use that nice library within a Smalltalk image, that's it.

## Fundamental structures

### `kann_t` 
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

On its class side we introduce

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
>__Observation 1__<br>
>Even though `x`, `g` and `c` are pointers to float, in the Smalltalk definition we have to use `void *` as >their types otherwise the uFFI framework yields just a single `float` when we send the corresponding messages >`KANN_t>>#x`, `KANN_t>>#g` and `KANN_t>>#c`, respectively. That arises from the need to bind the C function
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
>that would produce the FFI error with message `Could not coerce arguments` otherwise.

### `kad_node_t`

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

and coded in Smalltalk as

```smalltalk
KAD_node_t>>fieldsDesc 
^ #(
	uint8     			n_d;            
	uint8     			flag;       
	uint16    			op;         
	int     				n_child;    
	int     				tmp;        
	int     				ptr_size;   
	void      			*d;
	int     				ext_label;     
	uint   				ext_flag;      
	void      			*x;             
	void      			*g;             
	void       			*ptr;           
	void       			*gtmp;       
	void 					*child; 
	void					*pre;   
)
```
where

```smalltalk
FFIStructure subclass: #KAD_node_t
	instanceVariableNames: ''
	classVariableNames: 'OFFSET_CHILD OFFSET_D OFFSET_EXT_FLAG OFFSET_EXT_LABEL OFFSET_FLAG OFFSET_G OFFSET_GTMP OFFSET_N_CHILD OFFSET_N_D OFFSET_OP OFFSET_PRE OFFSET_PTR OFFSET_PTR_SIZE OFFSET_TMP OFFSET_X'
	package: 'KANN-uFFI'
```