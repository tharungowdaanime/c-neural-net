#include "nn.h"
#include <stdio.h>
#include <stdlib.h>


Network net_alloc(int in_dim,int hidden_dim,int out_dim,int batch_size ){
    Network n;
    n.in_dim = in_dim;
    n.out_dim = out_dim,n.hidden_dim=hidden_dim;
    
    n.w1 = mat_alloc(in_dim,hidden_dim);
    n.b1 = mat_alloc(1,hidden_dim);
    n.z1 = mat_alloc(batch_size,hidden_dim);
    n.a1 = mat_alloc(batch_size,hidden_dim);

    n.w2 = mat_alloc(hidden_dim,out_dim);
    n.b2 = mat_alloc(1,out_dim);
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

    mat_rand(&(n.w1),-0.5,0.5);
    mat_rand(&(n.w2),-0.5,0.5);

    mat_fill(&(n.b1), 0.1);
    mat_fill(&(n.b2), 0.01);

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
    mat_apply(&(net->z1),&(net->a1),sigmod_val);

    mat_mul(&(net->a1),&(net->w2),&(net->z2));
    add_bias(&(net->z2),&(net->b2),&(net->z2));
    mat_apply(&(net->z2),&(net->a2),sigmod_val);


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
    mat_sub(&(net->a2),y,&(net->delt2));
    mat_apply(&(net->a2),&(net->dsig2),sigmod_deriv);
    mat_hadamard(&(net->delt2),&(net->dsig2),&(net->delt2));
    scaler_mult(&(net->delt2),&(net->delt2),(1.0/(double)(net->delt2.rows)));
    mat_transpose(&(net->a1),&(net->a1_t));
    mat_mul(&(net->a1_t),&(net->delt2),&(net->dw2));
    column_sum(&(net->delt2),&(net->db2));
    mat_transpose(&(net->w2),&(net->w2_t));
    mat_mul(&(net->delt2),&(net->w2_t),&(net->prop1));
    mat_apply(&(net->a1),&(net->dsig1),sigmod_deriv);
    mat_hadamard(&(net->dsig1),&(net->prop1),&(net->delt1));
    mat_transpose(x,&(net->x_t));
    mat_mul(&(net->x_t),&(net->delt1),&(net->dw1));
    column_sum(&(net->delt1),&(net->db1));









}

void net_step(Network *net,double lr){
    mat_update(&(net->dw2),&(net->w2),lr);
    mat_update(&(net->db2),&(net->b2),lr);
    mat_update(&(net->dw1),&(net->w1),lr);
    mat_update(&(net->db1),&(net->b1),lr);


}

