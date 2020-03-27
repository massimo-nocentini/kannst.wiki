Described in the section https://en.wikipedia.org/wiki/Autoencoder.

The network topology is built in the message
```smalltalk
network: x
	| z t w r n_in n_hidden |
	n_in := x n_col.
	n_hidden := 64.
	w := Libkann weight: n_hidden cols: n_in.
	r := Libkann
		flag: (Libkautodiff constants at: #KAD_VAR)
		scalar: (n_in / n_hidden) sqrt asFloat.
	z := (Libkautodiff feed: 1 feed: n_in)
		ext_flag: (Libkann constants at: #KANN_F_IN) update: true asBit;
		ext_flag: (Libkann constants at: #KANN_F_TRUTH) update: true asBit;
		yourself.
	t := ((((((z dropout: 0 asFloat) cmul: w)
		add: (Libkann bias: n_hidden)) tanh mul: r) matmul: w)
		add: (Libkann bias: n_in)) sigm.
	t ext_flag: (Libkann constants at: #KANN_F_OUT) update: false asBit.
	t := t ce_bin: z.
	^ t
		ext_flag: (Libkann constants at: #KANN_F_COST) update: false asBit;
		yourself
```
and trained with
```smalltalk
test_MNISTDataset_TrainAndSave
	self
		onMNISTDataset_build: [ :x :y | self network: x ]
		train: [ :kann_t :x :y | 
			kann_t
				trainFNN1: 0.01
				miniSize: 64
				maxEpoch: 200
				maxDropStreak: 10
				fracVal: 0.1
				n: x n_row
				x: x x
				y: y x ]
		save: self aeModelPath fullName
```

Auto Encoders allow us to encode the original 1-digit
```
                            
                            
                            
                            
             +#            
             #:           
             +           
                         
                         
             ++           
             +           
             +           
             +           
             +           
                         
                         
                         
                         
             #+           
             #+           
            :+           
            #+           
           ::            
           :+              
                            
                            
                            
                            
```
with
```
                            
                            
                            
                            
             +@#            
             #@@:           
             @@@+           
             @@@            
             @@@            
             +@@+           
             @@@+           
             @@@+           
             @@@+           
             @@@+           
             @@@            
             @@@            
             @@@            
             @@@            
             #@@+           
             #@@+           
            :@@@+           
            #@@@+           
           :@@@:            
           :@+              
                            
                            
                            
                            

```
or the original 6-digit
```
                            
                            
                            
         =:                
         %:                
        .=                 
        =-                 
        #.                 
       .%                  
       ++      :--+:       
       *-     :%:      
       *-     *=:%#      
       *-    :-  *      
       *-    *-   *-     
       +=   .#    *-     
       .   *=    #%      
        #=  *-   -=      
        -*:.  -%%.      
         =%--*:       
          .+#.        
             %+-          
             +**:         
              +%*=.         
                            
                            
                            
                            
                            
```
with
```
                            
                            
                            
         =@:                
         %@:                
        .@=                 
        =@-                 
        #@.                 
       .@%                  
       +@+      :--+:       
       *@-     :%@@@@:      
       *@-     *@@=:%#      
       *@-    :@@-  *@      
       *@-    *@-   *@-     
       +@=   .@#    *@-     
       .@@   *@=    #%      
        #@=  *@-   -@=      
        -@@*:@@.  -%%.      
         =%@@@@--*@@:       
          .+@@@@@@#.        
             %@@+-          
             +@@**:         
              +%*=.         
                            
                            
                            
                            
                            
```
or the original 4-digit
```
                            
                            
                            
                            
             %%             
             %             
            -#:    #=       
           .#    .        
           #-    *        
          +*     #        
         :%.    ==        
         %-     #         
        :%      #         
        #:     =-         
              %   =      
             :# :#%      
        %*=--*-      
         +#*-        
           --*%*           
              .           
                          
              *            
              #.           
              #%.           
                            
                            
                            
                            
```
with
```
                            
                            
                            
                            
             %%             
             @%             
            -#:    #=       
           .@#    .@        
           #@-    *@        
          +@*     @#        
         :@%.    =@=        
         %@-     #@         
        :@%      @#         
        #@:     =@-         
        @@      %@   =      
        @@     :@# :#%      
        %@@*=--*@@@@@-      
         +@@@@@@@#*-        
           --*%@*           
              @@.           
              @@            
              @*            
              @#.           
              #%.           
                            
                            
                            
                            
```
or the original 0-digit
```
                            
                            
                            
                            
            :+#++           
           #:         
         +#++##        
         +     :       
         #+      #       
        :+      :+      
        #        +      
       :         #+      
       ++          +      
       +:          +      
       +          +      
       +                
       +                
       +#                
        #               
        ##        +     
         ++             
          +##+:++##      
            #+      
             +#+        
                            
                            
                            
                            
```
with
```
                            
                            
                            
                            
            :+#++           
           #@@@@@@:         
         +@@#++#@@@#        
         @@+     @@@:       
         #@+      #@@       
        :@@+      :@@+      
        @@#        @@+      
       :@@         #@+      
       +@+          @+      
       +@:          @+      
       @@+          @+      
       @@+          @@      
       @@+          @@      
       +@#          @@      
        @@#         @@      
        #@@#        @@+     
         +@@+       @@      
          +#@@#+:++#@#      
            #@@@@@@@@+      
             +@@@@#+        
                            
                            
                            
                            
```