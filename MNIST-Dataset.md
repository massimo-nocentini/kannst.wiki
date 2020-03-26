From https://en.wikipedia.org/wiki/MNIST_database:

>The MNIST database (Modified [National Institute of Standards and Technology](https://en.wikipedia.org/wiki/National_Institute_of_Standards_and_Technology) database) is a large database of handwritten digits that is commonly used for training various image processing systems. The database is also widely used for training and testing in the field of machine learning. It was created by "re-mixing" the samples from [NIST's original datasets](https://www.nist.gov/srd/upload/nistsd19.pdf). The creators felt that since NIST's training dataset was taken from American Census Bureau employees, while the testing dataset was taken from American high school students, it was not well-suited for machine learning experiments. Furthermore, the black and white images from NIST were normalized to fit into a 28x28 pixel bounding box and anti-aliased, which introduced grayscale levels.
>
>The MNIST database __contains 60,000 training images and 10,000 [testing images](https://doi.org/10.1016%2Fj.imavis.2004.03.008)__. Half of the training set and half of the test set were taken from NIST's training dataset, while the other half of the training set and the other half of the test set were taken from NIST's testing dataset. There have been a number of scientific papers on attempts to achieve the lowest error rate; one paper, using a hierarchical system of convolutional neural networks, manages to get an error rate on the MNIST database of 0.23%. The original creators of the database keep a list of some of the methods tested on it. In their original paper, they use a support-vector machine to get an error rate of 0.8%. An extended dataset similar to MNIST called EMNIST has been published in 2017, which contains 240,000 training images, and 40,000 testing images of handwritten digits and characters.

# ASCII art

This repository contains a copy of the dataset (originally taken from https://github.com/attractivechaos/kann/releases/tag/v0) splitted in four archives, two for training
- https://github.com/massimo-nocentini/kannst/blob/master/data-and-models/kann-data/mnist-train-x.knd.gz
- https://github.com/massimo-nocentini/kannst/blob/master/data-and-models/kann-data/mnist-train-y.knd.gz

containing observations and targets respectively. Also,
- https://github.com/massimo-nocentini/kannst/blob/master/data-and-models/kann-data/mnist-test-x.knd.gz
- https://github.com/massimo-nocentini/kannst/blob/master/data-and-models/kann-data/mnist-test-y.knd.gz

for testing with corresponding meaning. Clone this repository with
```bash
$ git clone git@github.com:massimo-nocentini/kannst.git
```
go into the data directory and gunzip them:
```bash
$ cd kannst/data-and-models/kann-data/
$ gunzip -k mnist-test-x.knd.gz
```
then the first 12 ASCII representations of contained digits can be generated with:
```bash
head -n 12 mnist-test-x.knd | ./mnist-ascii.pl
```
and should look like the followings
```
                            
                            
                            
                            
                            
                            
                            
      -#*+:.                
      %@@@@@########*:      
      :=:=*%@%@@@@%@@+      
            : :::: @@=      
                  -@%       
                  @-       
                 +@@.       
                :@@:        
                +@#         
                %@:         
               =@#          
              :@@:          
              %@*           
             #@%.           
            .@@-            
           .%@=             
           +@@:             
          :@@@:             
          =@@%.             
          =@%               
                            
                            
                            
                            
          ==*+-           
         *@@@@@@%.          
        *@@@%+*@@=          
       :@@%.   %@+          
       -@%    =@@:          
        .     %@@:          
             =@@#           
            :@@@:           
            +@@+            
           *@@*             
           @@@.             
          #@@+              
         -@@#               
         #@@+               
        +@@*                
        @@@                 
        @@@.         .++++  
        @@@@@@@@*+*@@@@@@@= 
        *@@@@@@@@@@@@@@*==: 
         ====*@@@*==.       
                            
                            
                            
                            
                            
                            
                            
                            
                            
                .@=         
                -@-         
                +@          
               .@+          
               -@:          
               #%           
              .@%           
              -@#           
              +@-           
             :@%            
             =*            
             *@-            
             @%             
            =@*             
            +@+             
            %@:             
           :@@:             
           +@%              
           %@=              
           #*               
                            
                            
                            
                            
                            
                            
                            
                            
             +@#.           
            .@@@=           
            #@@@=           
          =#@@@@*=:         
          @@@@@@@@%:        
         #@@@@@%@@@        
        :%@@@@+-:+@@=       
       .@@@@%+   .@@@=      
       .@@@#      =@@@.     
       .@@#.      .#@@.     
       .@@        .#@*     
       +@@        =@@@.     
       %@@       :@@@@.     
       %@@      +@@@%:      
       %@@     #%@@@#       
       %@@::%@@@@@@        
       =@@@@@@@@@@@+        
       .@@@@@@@@@#.         
        :+@@@@@@=           
          :*@*::.           
                            
                            
                            
                            
                            
                            
                            
                            
                            
          .%       :.       
          =@       +*       
          #@       -%       
         :@+       =@       
        .@%        #@       
        *@:        @       
       -@%        +@#       
       *@=       .@@:       
       %@        +@%        
       @*        *@*        
       %%        @@=        
       *@#----+*#@@=        
       .*@@@@@@@@@@         
         .----  *@@         
                =@@.        
                +@@         
                =@@         
                +@@         
                @@=         
                #:          
                            
                            
                            
                            
                            
                            
                            
                            
                -@=         
                %@@         
               -@@*         
               #@@:         
              :@@@          
              +@@#          
              #@@.          
             :@@@           
             =@@+           
             *@@.           
            :@@%            
            -@@*            
            *@@:            
           .@@%             
           -@@+             
           =@@              
           *@%              
           %@#              
           *@*              
           .*=              
                            
                            
                            
                            
                            
                            
                            
                            
          #+.         -     
         @@*         %@.    
        #@+         +@-     
       :@@         .@*      
       *@-        .@@-      
      *%         =@*       
      *@*        +@@        
      *@@#*::::+#@@*        
      :%@@@@@@@@@@%.        
        :+@@+++.@@*         
               .@%          
               *@:          
              -@@.          
              *@*           
              @@.           
             =@@            
             %@*  .         
             %@*-%*         
             %@@@*.         
             :#+            
                            
                            
                            
                            
                            
                            
                            
                            
                            
            +#              
          -%@@              
         .@@@@*             
         +@@@@@@=           
        .@@%#@@@@           
        -@#  -%@#          
        -@-   #@@#          
        *@*   @@@+          
        -@%.-*@@@@.         
         @@@@@#.%@+         
         :@@+  +@%.        
          :*+    *@*        
                 -@%        
                  *@=       
                  .@@.      
                   =@*      
                    %@.     
                    .@*     
                     #@.    
                      %-    
                            
                            
                            
                            
                            
                            
                  ... +-.   
               :*%@@@%@@@   
            .+@@@@@@@@@@@   
            :@@@@@@@%****   
         +: :@%@*=:         
        %@-  . .            
       *@+                  
      +@@                   
     -@%.                   
     +@*                    
     @@@=.                  
     @@@@+-=-..-.          
     +@@@@@@@@@@@@*         
      :%%@@@@@@@@@@=        
         ::#@@@@@@@*        
           =@@+:*@@*        
           .@@@#@@@+        
            *@@@@@*         
             #@@%+          
              -+            
                            
                            
                            
                            
                            
                            
                            
                            
                            
                            
                            
             .:+##-.        
           .+@@@@@@@%+      
         .*@@@%*+@#@%%=     
        *@@@#+   #.#@%@     
       =@@@+     %.:@@@     
      :@@%:     .=%@@*     
      :@@%=+***%@@@@@@.     
       *@@@@@@@@@@@*       
         +#*+*#@@@@+        
              *@@@-         
             =@@@-          
            -@@@%           
           :@@@@:           
           +@@@:            
           @@@+             
          %@@%              
         -@@:              
         %@@+               
         %@                
         ==                
                            
                            
                            
                            
                            
           : .=#==:         
          #@@@@@@@@@-       
         +@@@%#**#@@@.      
        .@@%:.    +@*      
        :@@=       +@@:     
        :@*         %@*     
        #@=         +@%     
       .%@:         -@%     
       =@*          -@%     
       %@:          -@%     
       %#           -@%     
       %#           -@%     
      -@#           *@%     
      -@#          :@@:     
      -@#         :*@#      
      :@#         *@%:      
       %%      .+#@@:       
       %@%#####@@@@*        
       -%@@@@@@@@@=         
        .%@@@@@*=           
                            
                            
                            
                            

```