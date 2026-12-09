# cnet
This is a two-layer neural network library written in C (`nn`+`matrix`) .

## What It Does

- The neural network here takes a matrix inpresenting the input data and tries to predict output data $p$
and then  compares that predicted data with actual data $y$ and computes loss , and it tries to minimize that loss so our model improves over time.

## How It Does 

The main idea is 
  - Take a input data matrix $X$ along with weight matrix $W$ and comupte $X \cdot W$*(Matrix Multiplication).
  This is gives us a linear combination of different features that are present in the input matrix $X$ , so during training we can control which features contribute more or less towards the target.Then add a matrix $B$ which is just a Bias Matrix . This captures the linear realtionship between inputs and outputs that we want to compute.Thus we have $Z = X \cdot W  + B$.

  - We know that most of the time the relationship between input and output is not linear , so to capture this non-linearity in the data we add a non-linear smooth continous activation function $f$ which just applies this function to all the elements of $Z$(the $Z$ we above computed) . This represents a single layer in our network thus $f(Z) = f(X \cdot W + B)$ is one layer . Mostly this is called the **Hidden layer** since we don't see the elements given by this operation. 

  - Then when we have the output given by this layer, we compute the loss (This tells us how far away is our predictions from desired targets(outputs)). Then we compute the gradient of loss with respeect to the weight and bias matrix. We compute the gradient because it represents how does changing the elements of the weight or bias matrix changes the loss , so we are trying to find the minima of the loss. 

  - After finding the gradient of loss with respect to weight and bias . we change our values in weight matrix (weights) by this equation `weights(i,k) -learing_rate*(weights_gradient(i,k))` here `weights(i,k)` is a element of weight matrix at `i`th row and `j`th column and `weights_gradient(i,k)` is the coressposnding gradient at `i`th row and `j`th column. we do this so we can change which features in $X$ contribute how much in the the prediction(This is known as Backpropogation).

  ## BackPropogatin
 
 - Our Model is able to learn through this techinque only , without this we wouldn't be able to train our model.The reason why backpropogation works and how we we able to compute $$\frac{\partial L}{\partial w}$$ is beacuse of chain rule . Suppose $y = f(g(x))$ with $u = g(x)$ and if want to find  $$\frac{dy}{dx}$$ then using chan rule we would have $$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$ similarly to compute the $$\frac{\partial L}{\partial w}$$ we compute the derivative of loss with output and then derivative of that output with input that is used to get that ouput, we keep on doing this until we get to the derivative of something with respect to weight or bias mattrix and then we multiply them all appropriately keeping in mind the dimensions of matrix to get $\frac{\partial L}{\partial w}$ and $\frac{\partial L}{\partial B}$.

 ## Project Structure

 - `matrix.h`/`matrix.c`- Handles core matrix operations such as allocation,transposition,arithmetic,element-wise operations, and momentm update helpers.
 - `nn.h`/`nn.c` - This esentially has `Network` struct,forward/backward passes,los functions,actiavtion/decayy/init setters and training/prediction rountines.
 - `main.c` -This basically uses the above two to create and run the network and loads the data to evaluate.


 ## My Model 
  - This model is 2 layer neural network model and each layer has its own weight matrix(`w1`,`w2`), bias matrix(`b1`,`b2`)  and activation functions which you can choose for each layer.
  - Layer 1 - The input matrix is first muliplied(matrix multiplication)by matrix `w1` and stored in `z1` to which we later add a bias matrix `b1` and store the result in same `z1` matrix , after this we apply activation function(sigmod or tanh) and tore the resullting matrix in `a1`.
  - Layer 2 - After Layer 1 has produced the output matrix `a1` , we take it's multiplication with `w2` matrix and save the result in `z2` matrix and add the bias `b2` to this and save it in `z2` matrix and apply an activation function and save it in `a2` matrix and then we compute the Loss.The process done till now is called the forward pass.
  -Then we would like to compute the $\frac{\partial L}{\partial w1}$,$\frac{\partial L}{\partial w2}$,$\frac{\partial L}{\partial b1}$ and $\frac{\partial L}{\partial b2}$ and then update the weights and biases.
- To compute this we backpropogate by starting from output activations `a2` and target `y` , gradients flow backward over a batch of size $N$ from layer 2 to layer 1:
  - **Output error (`delt2`):** For Softmax + Cross-Entropy (`LOSS_SOFTMAX_CE`), $\delta^{(2)} = \frac{1}{N}(a^{(2)} - y)$. For `LOSS_MSE` with sigmoid output, $\delta^{(2)} = \frac{1}{N}\bigl((a^{(2)} - y) \odot \sigma'(a^{(2)})\bigr)$.
  - **Layer 2 gradients (`dw2`, `db2`):**

    $$\frac{\partial L}{\partial W_2} = (a^{(1)})^{\top}\,\delta^{(2)}, \qquad \frac{\partial L}{\partial b_2} = \sum_{\text{rows}} \delta^{(2)}$$

  - **Propagate error to hidden layer (`prop1`, `delt1`):**

    $$\text{prop}_1 = \delta^{(2)}\,(W_2)^{\top}, \qquad \delta^{(1)} = \text{prop}_1 \odot g_1'(a^{(1)})$$

    where $g_1'$ is the derivative for `sigmod_deriv`(`ACT_SIGMOID`) or `tanh_deriv`(`ACT_TANH`).
  - **Layer 1 gradients (`dw1`, `db1`):**

    $$\frac{\partial L}{\partial W_1} = X^{\top}\,\delta^{(1)}, \qquad \frac{\partial L}{\partial b_1} = \sum_{\text{rows}} \delta^{(1)}$$

- **Parameter update (`net_step`):** This function updates `w1`, `b1`, `w2`, and `b2` using the learning rate and momentum helper (`mat_update_momentum`).




## Extensions
### Activation Functions
- In this model we primaily have two activation functions:-
       $$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$$ I choose this two functions because thier derivatives is easy to calculate:-
        $$ \sigma'(z) = \sigma(z)\bigl(1-\sigma(z)\bigr) $$
        $$\tanh'(z) = 1 - \tanh^2(z)$$
        **NOTE**:you can also add **ReLU** ($\max(0, z)$). Its derivative is $1$ (unlike sigmoid, whose derivative peaks at $0.25$ and saturates toward $0$ for large magnitudes), which often helps deeper networks avoid vanishing gradients.


### LOSS
- Here we have two functions to calculate the loss the **Mean Squared Error(`MSE`)** or **Cross Entropy Loss(`CE`)** paired with softmax function:- $$\text{MSE}(p, y) = \frac{1}{2N}\sum_{i=1}^{N}\sum_{j=1}^{K}\bigl(y_{i,j} - p_{i,j}\bigr)^2$$ and $$\mathcal{L}_{\text{CE}}(y, p) = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{K} y_{i,j}\log(p_{i,j} + \epsilon)$$ we use softmax as activation to the prior layer of the output when we apply Cross Entrypy Loss because the gradient of Cross Entopy plus softmax is easy to compute , which is $$\frac{\partial \mathcal{L}}{\partial z_j} = a^{(2)}_j - y_j$$ btw the softmax also amplifies the probability that's one reason why it would be usefull in classification problem . $$\text{softmax}(z_{i,j}) = \frac{\exp(z_{i,j} - m_i)}{\sum_{c=1}^{K}\exp(z_{i,c} - m_i)}, \qquad m_i = \max_{1 \le c \le K} z_{i,c}$$. I included Cross Entropy Loss since the graient it sends back is higher han that of Mean Squard Error Loss so our model learns pretty fast.

### Momentum 
- If you pay close attention to to backpropogation and why are we using the gradient to update the weight , you will realise what we are actually trying to do is find the minima of loss with respect to each individual parameter , so we can minimise the loss. Now if the loss keeps on decreasing when we move the weight to a particular direction this is analogous to a ball rolloing down a hill and the value of the weight being the velocity ,but in real world we know the ball has momentum , that is the velocity of the ball at the current time is influenced by the velocity of the ball in the past , where the influnce dimnishes as time grows (the velocity at $t$ is more influnced by velocity at $t-1$ more rather than $t-2$). Using this as an example rather than just updating the weight by the curent gardient we also use the histroy of updates which is multiplied by some momentum parameter $\beta$ belonging in $[0,1)$ which makes sure the updates which happened earlier have more influence than those happened later. in short :- $$v_t=\nabla_t+\beta\,v_{t-1}$$. Where $v_{t-1}$ is :- 
        $v_{t-1} = \nabla_{t-1} + \beta\,v_{t-2}$.
      
### Leraning Rate Decay
Intially we would like to start from big learning rate and the gradually decrease the learning rate because it helps the model make fast intial progress and settle smoothly near a minimum. The project has two way to do this linear decay and exponential decay over $T$ epochs (for each poch index $t$):.
- Linear Decay :-
          $\eta_t = \eta_{\text{start}} + \frac{t}{T - 1}\bigl(\eta_{\text{end}} - \eta_{\text{start}}\bigr)$
           where $\eta_{\text{start}}$ is learning rate we start with and $\eta_{\text{end}}$ is the learning rate we deacy to, in linear fashin in ${T}$ epochs , where at each epoch ${t}$ we decay by $\frac{t}{T - 1}\bigl(\eta_{\text{end}} - \eta_{\text{start}}\bigr)$.
- Exponentail Decay :-
          $\eta_t = \eta_{\text{start}} \left(\frac{\eta_{\text{end}}}{\eta_{\text{start}}}\right)^{\frac{t}{T - 1}}$. Similar to linear deacy $\eta_{\text{start}}$ is the learning rate we start by and $\eta_{\text{end}}$ is the learning rate we desire to reach, where at ecah epoch ${t}$ we decay by a factor of $\frac{\eta_{\text{end}}}{\eta_{\text{start}}}^{\frac{t}{T-1}}$ over the inteval of ${T}$ epochs.
      


## Things To Add/Improve
 - Expand it to multilayer network and test it on different data set like MNIST digit recognition.
 - Add dropout if you want to take to a higher level,so the model does not overfit.
 - Here to create the matrix i have used calloc but you can make it more challenging by using malloc but first create rows and make those rows hold the column , which in turn the columns will hold the values(NOTE:- if during midway of creating the columns if malloc gives NULL, you must free the columns that were created before).
 - mExtend the architecture toward convolutional layers (CNN) for image data.
 - for now this only works with wine.data but you can change that by tweaking the main.c to work to the data your liking.

 ## DataSet
  Get the dataset by cliking [UCI Wine Dataset](https://archive.ics.uci.edu/ml/datasets/Wine)







