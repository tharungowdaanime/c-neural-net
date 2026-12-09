#ifndef NN_H
#define NN_H
#include "matrix.h"

typedef struct Matrix Matrix;
typedef enum{
    LOSS_MSE=0,
    LOSS_SOFTMAX_CE=1
}LossType;

typedef enum{
    INIT_UNIFORM = 0,
    INIT_GLOROT = 1,
}WeightInitType;


typedef enum{
    LR_DECAY_NONE = 0,
    LR_DECAY_LINEAR = 1,
    LR_DECAY_EXP = 2,
}LrDecayType;


typedef double (*ActDerivFn)(double);
typedef enum{
    ACT_SIGMOID =0,
    ACT_TANH=1,
}ActivationType;
typedef struct Network{
    int in_dim;
    int out_dim;
    int hidden_dim;

    Matrix w1;
    Matrix b1;
    Matrix z1;
    Matrix a1;

    Matrix w2;
    Matrix b2;
    Matrix z2;
    Matrix a2;

    Matrix delt2;
    Matrix dsig2;

    Matrix a1_t;
    Matrix dw2;
    Matrix db2;

    Matrix w2_t;
    Matrix prop1;


    Matrix dsig1;
    Matrix delt1;

    Matrix x_t;
    Matrix dw1;
    Matrix db1;

    Matrix uw1;
    Matrix uw2;
    Matrix ub1;
    Matrix ub2;

    double momentum;

    LossType losstype;

    ActivationType act_type;

    LrDecayType lr_decay_type;
    double lr_start;
    double lr_end;

    WeightInitType init_type;
}Network;


void net_set_loss(Network *net,LossType losstype);
Network net_alloc(int in_dim, int hidden_dim, int out_dim, int batch_size);
void net_free(Network *net);
void net_forward(Network *net, const Matrix *x);
double mse_loss(const Matrix *p,const Matrix *y);
void net_backward(const Matrix *x,Network *net,const Matrix *y);
void net_step(Network *net,double lr);
void net_train(Network *net,const Matrix *x , const Matrix *y,int epochs,double lr,int log_every);
void net_predict(Network *net,const Matrix *x,Matrix *out);
void softmax_rows(const Matrix *logits,Matrix *probs);
double cross_entropy_loss(const Matrix *y,const Matrix *probs);
void net_set_activation(Network *net,ActivationType act_type);
void net_set_momentum(Network *net,double momentum);
void net_set_no_decay(Network *net);
void net_set_linear_decay(Network *net,double lr_start,double lr_end);
void net_set_exp_decay(Network *net,double lr_start,double lr_end);

void net_set_init(Network *net,WeightInitType init_type);
void net_init_weights(Network *net);








#endif