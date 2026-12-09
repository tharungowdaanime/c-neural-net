#include "nn.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>




static ActDerivFn choose_hidden_deriv(ActivationType act_type){
    if(act_type==ACT_TANH){
        return tanh_deriv;
    }
    return sigmod_deriv;
}

void net_set_loss(Network *net,LossType losstype){
    if(!net){
        return ;
    }
    net->losstype = losstype;
}
void net_set_activation(Network *net,ActivationType act_type){
    if(!net){
        return;
    }
    net->act_type = act_type;

}
void net_set_momentum(Network *net,double momentum){
    if(!net){
        return;
    }
    net->momentum = momentum;
}

static void init_weight_matrix(Matrix *w,int fan_in,int fan_out,WeightInitType init_type){
    if(!w||fan_in<0||fan_out<0){
        return;
    }
    if(init_type==INIT_GLOROT){
        double scale = 2.0/(double)(fan_in+fan_out);
        mat_rand(w,-scale,scale);
    }else{
        mat_rand(w,-0.5,0.5);
    }
} 

void net_init_weights(Network *net){
    if(!net){
        return ;
    }
    init_weight_matrix(&(net->w1),net->in_dim,net->hidden_dim,net->init_type);
    init_weight_matrix(&(net->w2),net->hidden_dim,net->out_dim,net->init_type);

    mat_fill(&(net->b1),0.1);
    mat_fill(&(net->b2),0.01);

    mat_fill(&(net->uw1),0.0);
    mat_fill(&(net->uw2),0.0);
    mat_fill(&(net->ub1),0.0);
    mat_fill(&(net->ub2),0.0);
}

void net_set_init(Network *net,WeightInitType init_type){
    if(!net){
        return;
    }
    net->init_type = init_type;
    net_init_weights(net);
}

Network net_alloc(int in_dim,int hidden_dim,int out_dim,int batch_size ){
    Network n;
    n.in_dim = in_dim;
    n.out_dim = out_dim,n.hidden_dim=hidden_dim;
    
    n.w1 = mat_alloc(in_dim,hidden_dim);
    n.uw1 = mat_alloc(in_dim,hidden_dim);
    n.b1 = mat_alloc(1,hidden_dim);
    n.ub1 = mat_alloc(1,hidden_dim);
    n.z1 = mat_alloc(batch_size,hidden_dim);
    n.a1 = mat_alloc(batch_size,hidden_dim);

    n.w2 = mat_alloc(hidden_dim,out_dim);
    n.uw2= mat_alloc(hidden_dim,out_dim);
    n.b2 = mat_alloc(1,out_dim);
    n.ub2 = mat_alloc(1,out_dim);
    n.z2 = mat_alloc(batch_size,out_dim);
    n.a2 = mat_alloc(batch_size,out_dim);
    n.delt2 = mat_alloc(batch_size,out_dim);
    n.dsig2 = mat_alloc(batch_size,out_dim);
    n.a1_t = mat_alloc(hidden_dim,batch_size);
    n.dw2 = mat_alloc(hidden_dim,out_dim);
    n.db2 = mat_alloc(1,out_dim);
    n.w2_t = mat_alloc(out_dim,hidden_dim);
    n.prop1 = mat_alloc(batch_size,hidden_dim);
    n.dsig1 = mat_alloc(batch_size,hidden_dim);
    n.delt1 = mat_alloc(batch_size,hidden_dim);
    n.x_t = mat_alloc(in_dim,batch_size);
    n.dw1 = mat_alloc(in_dim,hidden_dim);
    n.db1 = mat_alloc(1,hidden_dim);


    // n.dw2 = mat_alloc()

    //mat_rand(&(n.w1),-0.5,0.5);
    //mat_rand(&(n.w2),-0.5,0.5);

    //mat_fill(&(n.b1), 0.1);
   // mat_fill(&(n.b2), 0.01);
    n.losstype = LOSS_MSE;
    n.act_type = ACT_SIGMOID;
    n.momentum = 0.0;
    n.lr_decay_type = LR_DECAY_NONE;
    n.lr_start =0.0;
    n.lr_end = 0.0;
    n.init_type = INIT_UNIFORM;
    net_init_weights(&n);


    return n;


}

void net_free(Network *net) {
    if (!net) return;
    mat_free(&(net->a2));
    mat_free(&(net->z2));
    mat_free(&(net->b2));
    mat_free(&(net->w2));
    mat_free(&(net->a1));
    mat_free(&(net->z1));
    mat_free(&(net->b1));
    mat_free(&(net->w1));
    mat_free(&(net->delt2));
    mat_free(&(net->dsig2));
    mat_free(&(net->a1_t));
    mat_free(&(net->dw2));
    mat_free(&(net->db2));
    mat_free(&(net->w2_t));
    mat_free(&(net->prop1));
    mat_free(&(net->dsig1));
    mat_free(&(net->delt1));
    mat_free(&(net->x_t));
    mat_free(&(net->dw1));
    mat_free(&(net->db1));
    mat_free(&(net->uw1));
    mat_free(&(net->uw2));
    mat_free(&(net->ub2));
    mat_free(&(net->ub1));

}

static void add_bias(const Matrix *a, const Matrix *b,Matrix *dist){
    if(dist->rows!=a->rows||dist->cols!=a->cols||b->rows!=1||b->cols!=a->cols){
        printf("Not Possible dim mismatch");
        exit(EXIT_FAILURE);
    }
    for(int i =0;i<a->rows;i++){
        for(int j =0;j<a->cols;j++){
            int idx = i*a->cols+j;
            dist->data[idx] = a->data[idx]+b->data[j];
        }
    }
}

void net_forward(Network *net, const Matrix *x){
    if(x->rows!=net->z1.rows||x->cols!=net->in_dim){
        printf("Matrix Multiplication Not commutable");
        return;
    }
    //layer1
    mat_mul(x,&(net->w1),&(net->z1));
    add_bias(&(net->z1),&(net->b1),&(net->z1));
    if(net->act_type==ACT_SIGMOID){
        mat_apply(&(net->z1),&(net->a1),sigmod_val);

    }else{
        mat_apply(&(net->z1),&(net->a1),tanh_val);
    }
    // mat_apply(&(net->z1),&(net->a1),sigmod_val);

    mat_mul(&(net->a1),&(net->w2),&(net->z2));
    add_bias(&(net->z2),&(net->b2),&(net->z2));
    if(net->losstype==LOSS_SOFTMAX_CE){
        softmax_rows(&(net->z2),&(net->a2));
    }
    else{
        
        mat_apply(&(net->z2),&(net->a2),sigmod_val);
    }


}

double mse_loss(const Matrix *p,const Matrix *y){
    if(p->rows!=y->rows||p->cols!=y->cols){
        printf("Dim MisMatch Between the Matrixes");
        exit(EXIT_FAILURE);
    }
    double sum = 0;
    int total = p->rows*p->cols;
    for(int i =0;i<total;i++){
        double diff = (y->data[i])-(p->data[i]);
        sum += (diff*diff);

    }
    return (0.5*sum)/(y->rows);


}

void net_backward(const Matrix *x,Network *net,const Matrix *y){
    if(net->a2.rows!=y->rows||net->a2.cols!=y->cols){
        printf("Output Dim Nnot Matched");
        exit(EXIT_FAILURE);
    }
    //mat_sub(&(net->a2),y,&(net->delt2));
    if(net->losstype==LOSS_MSE){
        mat_sub(&(net->a2),y,&(net->delt2));
        mat_apply(&(net->a2),&(net->dsig2),sigmod_deriv);
        mat_hadamard(&(net->delt2),&(net->dsig2),&(net->delt2));
        

    }
    else{
       mat_sub(&(net->a2),y,&(net->delt2));

    }
    scaler_mult(&(net->delt2),&(net->delt2),(1.0/(double)(net->delt2.rows)));
    mat_transpose(&(net->a1),&(net->a1_t));
    mat_mul(&(net->a1_t),&(net->delt2),&(net->dw2));
    column_sum(&(net->delt2),&(net->db2));
    mat_transpose(&(net->w2),&(net->w2_t));
    mat_mul(&(net->delt2),&(net->w2_t),&(net->prop1));
    ActDerivFn deriv = choose_hidden_deriv(net->act_type);
    mat_apply(&(net->a1),&(net->dsig1),deriv);
    mat_hadamard(&(net->dsig1),&(net->prop1),&(net->delt1));
    mat_transpose(x,&(net->x_t));
    mat_mul(&(net->x_t),&(net->delt1),&(net->dw1));
    column_sum(&(net->delt1),&(net->db1));









}

void net_step(Network *net,double lr){
    double beta = net->momentum;
    //momentum enabled
    mat_update_momentum(&(net->dw2),&(net->uw2),&(net->w2),lr,beta);
    mat_update_momentum(&(net->db2),&(net->ub2),&(net->b2),lr,beta);
    mat_update_momentum(&(net->dw1),&(net->uw1),&(net->w1),lr,beta);
    mat_update_momentum(&(net->db1),&(net->ub1),&(net->b1),lr,beta);
    // mat_update(&(net->dw2),&(net->w2),lr);
    // mat_update(&(net->db2),&(net->b2),lr);
    // mat_update(&(net->dw1),&(net->w1),lr);
    // mat_update(&(net->db1),&(net->b1),lr);
}

void net_set_linear_decay(Network *net,double lr_start,double lr_end){
    if(!net){
        return;
    }
    net->lr_decay_type = LR_DECAY_LINEAR;
    net->lr_start = lr_start;
    net->lr_end = lr_end;


}

void net_set_exp_decay(Network *net,double lr_start,double lr_end){
    if(!net){
        return;
    }
    net->lr_decay_type = LR_DECAY_EXP;
    net->lr_start = lr_start;
    net->lr_end = lr_end;

}

void net_set_no_decay(Network *net){
    if(!net){
        return;

    }
    net->lr_decay_type = LR_DECAY_NONE;
}

static double compute_epoch_lr(const Network *net,double fallback_lr,int epoch,int total_epochs){
    if(!net||net->lr_decay_type==LR_DECAY_NONE){
        return fallback_lr;
    }
    if(total_epochs<=0){
        return net->lr_start;
    }
    double t = ((double)epoch)/((double)total_epochs);
    if(t<0.0){
        t=0.0;
    }
    if(t>1.0){
        t=1.0;
    }
    if(net->lr_decay_type==LR_DECAY_LINEAR){

        return net->lr_start-((net->lr_start-net->lr_end)*t);
    }
    if(net->lr_decay_type==LR_DECAY_EXP){
        if(net->lr_start<=0.0||net->lr_end<=0.0){
            return net->lr_start;
        }
    
        return net->lr_start*pow((net->lr_end/net->lr_start),t);
    }
    return fallback_lr;

}



void net_train(Network *net,const Matrix *x,const Matrix *y,int epochs,double lr,int log_every){
    if(!net||!x||!y||epochs<0){
        printf("Inavlid arguments passed to train");
        exit(EXIT_FAILURE);
    }
    for(int epoch = 0;epoch<=epochs;epoch++){
        net_forward(net,x);
        if(log_every>0&&(epoch%log_every==0)){
           double loss = (net->losstype==LOSS_SOFTMAX_CE?cross_entropy_loss(y,&(net->a2)):mse_loss(&(net->a2),y));
           printf("Epoch %d | Loss %.6f\n",epoch,loss);
        }
        net_backward(x,net,y);
        double cur_lr = compute_epoch_lr(net,lr,epoch,epochs);
        net_step(net,cur_lr);
    }
}

void net_predict(Network *net,const Matrix *x,Matrix *out){
    if(!net||!x||!out){
        printf("NULL Pointer Passed To net_prediction\n");
        exit(EXIT_FAILURE);
    }
    if(x->rows!=out->rows||net->out_dim!=out->cols){
        printf("Precidtion Output Matrix Dimension Mismatch\n");
        exit(EXIT_FAILURE);
    }
    net_forward(net,x);
    int total = out->rows*out->cols;
    for(int i =0;i<total;i++){
        out->data[i] = (net->a2.data)[i];
    }


}

void softmax_rows(const Matrix *logits, Matrix *probs) {
    if (!logits || !probs || logits->rows != probs->rows || logits->cols != probs->cols) {
        printf("The softmax matrix mismatch\n");
        exit(EXIT_FAILURE);
    }

    int rows = logits->rows;
    int cols = logits->cols;

    for (int i = 0; i < rows; i++) {
        double max_value = mat_get(logits, i, 0);
        for (int j = 1; j < cols; j++) {
            double v = mat_get(logits, i, j);
            if (v > max_value) {
                max_value = v;
            }
        }

        double sum_exp = 0.0;
        for (int j = 0; j < cols; j++) {
            double e = exp(mat_get(logits, i, j) - max_value);
            mat_set(probs, i, j, e);
            sum_exp += e;
        }

        for (int j = 0; j < cols; j++) {
            double p = mat_get(probs, i, j) / sum_exp;
            mat_set(probs, i, j, p);
        }
    }
}

double cross_entropy_loss(const Matrix *y, const Matrix *probs){
    if(!y||!probs||probs->rows!=y->rows||y->cols!=probs->cols){
        printf("Probablity Matrix Dim Mismatch");
        exit(EXIT_FAILURE);
    }
    const double eps = 1e-12;
    double total_loss = 0.0;
    int rows = probs->rows;
    int cols = probs->cols;
    for(int i =0;i<rows;i++){
        for(int j =0;j<cols;j++){
            double target = mat_get(y,i,j);
            if(target>0.0){
                double p = mat_get(probs,i,j);
                total_loss += -target*(log(p+eps));
            }
        }
    }
    return total_loss/(double)rows;
}
