#ifndef NN_H
#define NN_H
#include "matrix.h"

typedef struct Matrix Matrix;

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
}Network;

Network net_alloc(int in_dim, int hidden_dim, int out_dim, int batch_size);
void net_free(Network *net);
void net_forward(Network *net, const Matrix *x);
double mse_loss(const Matrix *p,const Matrix *y);
void net_backward(const Matrix *x,Network *net,const Matrix *y);
void net_step(Network *net,double lr);





#endif