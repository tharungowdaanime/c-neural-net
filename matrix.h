#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>

typedef struct Matrix
{
    int rows;
    int cols;
    double *data;
}Matrix;
Matrix mat_alloc(int rows,int cols);
void mat_free(Matrix *m);
static inline double mat_get(const Matrix *m, int r, int col) {
    return m->data[r * m->cols + col];
}

static inline void mat_set(Matrix *m, int r, int c, double val) {
    m->data[r * m->cols + c] = val;
}
void mat_fill(Matrix *m,double val);
void mat_add(const Matrix *a,const Matrix*b,Matrix *dist);
void mat_mul(const Matrix *a,const Matrix *w,Matrix *dist);
void mat_transpose(const Matrix *a,Matrix *dist);
void mat_print(const Matrix *m);
double sigmod_val(double x);
double sigmod_deriv(double a);
void mat_apply(const Matrix *source,Matrix *dst,double (*fn)(double));
void mat_rand(Matrix *m,double min_val,double max_val);
void mat_sub(const Matrix *a,const Matrix *b,Matrix *dst);
void mat_hadamard(const Matrix *a,const Matrix *b,Matrix *dst);
void column_sum(const Matrix *a,Matrix *b);
void scaler_mult(const Matrix *a,Matrix *b,double scaler);
void mat_update(const Matrix *deriv_mat,Matrix *mat,double lr);
int mat_arg_max(const Matrix *a,int r);
double tanh_val(double z);
double tanh_deriv(double z);
void mat_update_momentum(const Matrix *grad,Matrix *prev_update,Matrix *param,double lr,double momentum);







#endif