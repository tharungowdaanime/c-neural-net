#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <math.h>
#include "matrix.h"


// typedef struct {
//     int rows;
//     int cols;
//     double *data;
// } Matrix;

Matrix mat_alloc(int rows,int cols){
    if(rows<=0||cols<=0){
        printf("Number of Rows or Cols is less than 0");
        exit(EXIT_FAILURE);
    }
    Matrix m;
    m.rows = rows,m.cols=cols;
    m.data = (double *)calloc((size_t)rows*(size_t)cols,sizeof(double));
    if(!m.data){
        printf("The malloc ran out of memory");
        exit(EXIT_FAILURE);
    }
    return m;
}

void mat_free(Matrix *m){
    if(m->data==NULL){
        return;
    }
    free(m->data);
    m->data=NULL;
    m->rows=0,m->cols=0;

}

// static inline double mat_get(const Matrix *m,int r, int col) {
//     return m->data[r*m->cols+col];
// }
// static inline void mat_set(Matrix *m, int r, int c, double val) {
//     m->data[r * m->cols + c] = val;
// }

void mat_fill(Matrix *m,double val){
    int total = m->rows*m->cols;
    for(int i =0;i<total;i++){
        m->data[i]= val;
    }
}

void mat_add(const Matrix *a,const Matrix*b,Matrix *dist){
    if((a->rows!=b->rows)||(a->cols!=b->cols)||(a->rows!=dist->rows)||(a->cols!=dist->cols)){
        printf("Matrix size not matched");
        exit(EXIT_FAILURE);
    }
    int cont = a->rows*a->cols;
    for(int i =0;i<cont;i++){
        dist->data[i] = (a->data[i]+b->data[i]);

    }
}


void mat_mul(const Matrix *a,const Matrix *w,Matrix *dist){
    if((a->cols!=w->rows)||(a->rows!=dist->rows)||(w->cols!=dist->cols)){
        printf("Matrix Mult Not commutable");
        exit(EXIT_FAILURE);
    }
    mat_fill(dist,0.0);
    for(int i =0;i<a->rows;i++){
        for(int k =0;k<a->cols;k++){
            double a_ik = mat_get(a,i,k);
            for(int j =0;j<w->cols;j++){
                dist->data[i*dist->cols+j] += a_ik*mat_get(w,k,j);
            }
        }
    }

}

void mat_transpose(const Matrix *a,Matrix *dist){
    if(dist->rows!=a->cols||dist->cols!=a->rows){
        printf("Dim Not Matched");
        exit(EXIT_FAILURE);
    }
    for(int i =0;i<a->rows;i++){
        for(int j =0;j<a->cols;j++){
            mat_set(dist,j,i,mat_get(a,i,j));
        }
    }
}

void mat_print(const Matrix *m) {
    for (int r = 0; r < m->rows; r++) {
        for (int c = 0; c < m->cols; c++) {
            printf("%8.4f ", mat_get(m, r, c));
        }
        printf("\n");
    }
}

double tanh_val(double z){
    return tanh(z);
}

double tanh_deriv(double a){
    return (1-(a*a));
}
double sigmod_val(double x){
    if(x>=0.0){
        return 1/(1+exp(-x));
    }
    double ex = exp(x);
    return ex/(1+ex);
}

double sigmod_deriv(double a){
    return a*(1.0-a);
}

void mat_apply(const Matrix *source ,Matrix *dst,double (*fn)(double)){
    if(source->rows!=dst->rows||source->cols!=dst->cols){
        printf("Dimensions Mismatch");
        exit(EXIT_FAILURE);
    }
    int total = source->rows*source->cols;
    for(int i = 0;i<total;i++){
        dst->data[i] = fn(source->data[i]);
    }
}

void mat_rand(Matrix *m,double min_val,double max_val){
    int total = m->rows*m->cols;
    for(int i =0;i<total;i++){
        m->data[i] = (min_val)+(((double)rand())/((double)RAND_MAX +1.0))*(max_val-min_val);
    }
}

void mat_sub(const Matrix *a,const Matrix *b,Matrix *dst){
    if(a->rows!=b->rows||a->cols!=b->cols||a->rows!=dst->rows||a->cols!=dst->cols){
        printf("Dim Mismatched");
        exit(EXIT_FAILURE);
    }
    int idx = a->rows*a->cols;
    for (int i = 0; i < idx; i++)
    {
        dst->data[i] = (a->data[i]-b->data[i]);
    }
    
}

void mat_hadamard(const Matrix *a,const Matrix *b,Matrix *dst){
    if(a->rows!=b->rows||a->cols!=b->cols||a->rows!=dst->rows||a->cols!=dst->cols){
        printf("Dim Mismatched");
        exit(EXIT_FAILURE);
    }
    int idx = a->rows*a->cols;
    for (int i = 0; i < idx; i++)
    {
        dst->data[i] = (a->data[i])*(b->data[i]);
    }
    

}


void column_sum(const Matrix *a, Matrix *dst){
    if(a->cols!=dst->cols||dst->rows!=1){
        printf("Not Possible");
        exit(EXIT_FAILURE);
    }
    for(int j=0;j<a->cols;j++){
        double total = 0.0;
        for(int i =0;i<a->rows;i++){
            total += a->data[i*a->cols+j];
        }
        dst->data[j] = total;
    }
}

void scaler_mult(const  Matrix *a,Matrix *b,double scaler){
    if(a->rows!=b->rows||a->cols!=b->cols){
        printf("Not Possible Since Dim Mismatch");
        exit(EXIT_FAILURE);
    }
    int total = a->rows*a->cols;
    for(int i =0;i<total;i++){
        b->data[i] = scaler*(a->data[i]);
    }


}

void mat_update(const Matrix *deriv_mat,Matrix *mat,double lr){
    if(deriv_mat->cols!=mat->cols||deriv_mat->rows!=mat->rows){
        printf("Dim Mismatch");
        exit(EXIT_FAILURE);
    }
    int total = mat->rows*mat->cols;
    for(int i =0;i<total;i++){
        mat->data[i] -= lr*(deriv_mat->data[i]);
    }
}
int mat_arg_max(const Matrix *a, int r) {
    if (!a || r < 0 || r >= a->rows || a->cols <= 0) {
        printf("Invalid arguments to mat_arg_max\n");
        exit(EXIT_FAILURE);
    }
    int best_col = 0;
    double max_val = a->data[r * a->cols + 0];
    for (int i = 1; i < a->cols; i++) {
        double v = a->data[r * a->cols + i];
        if (v > max_val) {
            max_val = v;
            best_col = i;
        }
    }
    return best_col;
}

void mat_update_momentum(const Matrix *grad,Matrix *prev_update,Matrix *param,double lr,double momentum){
    if(!grad||!prev_update||!param||grad->rows!=param->rows||grad->cols!=param->cols||prev_update->rows!=param->rows||prev_update->cols!=param->cols){
        printf("Dim Mismatch in mat_update_momentum");
        exit(EXIT_FAILURE);
    }
    int total = param->rows*param->cols;
    for(int i =0;i<total;i++){
        double u = lr*(grad->data[i])+momentum*(prev_update->data[i]);
        prev_update->data[i] = u;
        param->data[i] -= u;
    }
}