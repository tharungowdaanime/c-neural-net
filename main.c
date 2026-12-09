#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "matrix.h"
#include "nn.h"


int load_uci_wine_csv(const char *path, int in_dim, int out_dim,
                      Matrix *x, Matrix *y) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror("fopen");
        return -1;
    }

    char line[4096];
    int row_cap = 200;
    int n_rows = 0;

    double *x_buf = malloc((size_t)row_cap * (size_t)in_dim * sizeof(double));
    int *labels = malloc((size_t)row_cap * sizeof(int));
    if (!x_buf || !labels) {
        fclose(fp);
        free(x_buf);
        free(labels);
        return -1;
    }

    while (fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') continue;

        if (n_rows >= row_cap) {
            row_cap *= 2;
            double *new_x = realloc(x_buf, (size_t)row_cap * (size_t)in_dim * sizeof(double));
            int *new_lbl = realloc(labels, (size_t)row_cap * sizeof(int));
            if (!new_x || !new_lbl) {
                fclose(fp);
                free(new_x ? new_x : x_buf);
                free(new_lbl ? new_lbl : labels);
                return -1;
            }
            x_buf = new_x;
            labels = new_lbl;
        }

        char *tok = strtok(line, ",");
        if (!tok) continue;

        char *endptr = NULL;
        int cls_1_based = (int)strtol(tok, &endptr, 10);
        int cls = cls_1_based - 1; /* Map 1..3 -> 0..2 */
        if (endptr == tok || cls < 0 || cls >= out_dim) {
            continue;
        }

        int col = 0;
        int parse_ok = 1;
        while (col < in_dim) {
            tok = strtok(NULL, ",");
            if (!tok) {
                parse_ok = 0;
                break;
            }
            double val = strtod(tok, &endptr);
            if (endptr == tok) {
                parse_ok = 0;
                break;
            }
            x_buf[(size_t)n_rows * (size_t)in_dim + (size_t)col] = val;
            col++;
        }

        if (!parse_ok || col != in_dim) {
            continue;
        }

        labels[n_rows] = cls;
        n_rows++;
    }

    fclose(fp);

    if (n_rows == 0) {
        free(x_buf);
        free(labels);
        return -1;
    }

    *x = mat_alloc(n_rows, in_dim);
    *y = mat_alloc(n_rows, out_dim);
    mat_fill(y, 0.0);

    for (int i = 0; i < n_rows; i++) {
        for (int j = 0; j < in_dim; j++) {
            mat_set(x, i, j, x_buf[(size_t)i * (size_t)in_dim + (size_t)j]);
        }
        mat_set(y, i, labels[i], 1.0);
    }

    free(x_buf);
    free(labels);
    return n_rows;
}
static void shuffle_indices(int *idx,int n){
    for(int i = n-1;i>0;i--){
        int j = rand()%(i+1);
        int temp = idx[i];
        idx[i] = idx[j];
        idx[j] = temp;

    }
}

static void split_train_test(const Matrix *x, const Matrix *y,double train_ratio, unsigned int seed,Matrix *x_train, Matrix *y_train,
                             Matrix *x_test, Matrix *y_test) {
    int n = x->rows;
    int *idx = malloc((size_t)n * sizeof(int));
    if (!idx) {
        printf("Out of memory in split_train_test\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < n; i++){
        idx[i] = i;
    }
    srand(seed);
    shuffle_indices(idx, n);

    int n_train = (int)(train_ratio * (double)n);
    if (n_train < 1){
        n_train = 1;
    }
    if (n_train >= n){
        n_train = n - 1;
    }
    int n_test = n - n_train;

    *x_train = mat_alloc(n_train, x->cols);
    *y_train = mat_alloc(n_train, y->cols);
    *x_test  = mat_alloc(n_test, x->cols);
    *y_test  = mat_alloc(n_test, y->cols);

    for (int i = 0; i < n_train; i++) {
        int src = idx[i];
        for (int j = 0; j < x->cols; j++) mat_set(x_train, i, j, mat_get(x, src, j));
        for (int j = 0; j < y->cols; j++) mat_set(y_train, i, j, mat_get(y, src, j));
    }

    for (int i = 0; i < n_test; i++) {
        int src = idx[n_train + i];
        for (int j = 0; j < x->cols; j++) mat_set(x_test, i, j, mat_get(x, src, j));
        for (int j = 0; j < y->cols; j++) mat_set(y_test, i, j, mat_get(y, src, j));
    }

    free(idx);
}

static void fit_and_apply_standardization(Matrix *x_train, Matrix *x_test) {
    const double eps = 1e-8;
    int cols = x_train->cols;
    int n_train = x_train->rows;

    double *means = malloc((size_t)cols * sizeof(double));
    double *stds  = malloc((size_t)cols * sizeof(double));
    if (!means||!stds) {
        printf("Out of memory in standardization\n");
        exit(EXIT_FAILURE);
    }

    for (int j = 0;j<cols; j++) {
        double sum = 0.0;
        for (int i = 0;i<n_train; i++) {
            sum += mat_get(x_train, i, j);
        }
        means[j] = sum/(double)n_train;

        double sq_sum = 0.0;
        for (int i = 0;i<n_train; i++) {
            double diff=mat_get(x_train, i, j)-means[j];
            sq_sum += diff * diff;
        }
        stds[j] = sqrt(sq_sum / (double)n_train);
    }

    for (int i=0; i<x_train->rows; i++) {
        for (int j =0;j<cols; j++) {
            double v = (mat_get(x_train, i, j)-means[j]) /(stds[j] + eps);
            mat_set(x_train, i, j, v);
        }
    }

    for (int  i=0; i<x_test->rows; i++) {
        for (int j =0;j < cols; j++) {
            double v = (mat_get(x_test, i, j) - means[j]) / (stds[j] + eps);
            mat_set(x_test, i, j, v);
        }
    }

    free(stds);
    free(means);
}

static void copy_mat_data(const Matrix *src,Matrix *dst){
    int total = src->rows*src->cols;
    for(int i =0;i<total;i++){
        dst->data[i] = src->data[i];
    }
}


static void sync_weights_for_eval(const Network *trained, Network *eval_net){
    eval_net->losstype = trained->losstype;
    eval_net->act_type = trained->act_type;
    copy_mat_data(&(trained->w1),&(eval_net->w1));
    copy_mat_data(&(trained->b1),&(eval_net->b1));
    copy_mat_data(&(trained->w2),&(eval_net->w2));
    copy_mat_data(&(trained->b2),&(eval_net->b2));
}

static double evaluate_accuracy(const Network *trained, const Matrix *x, const Matrix *y) {
    Network eval_net = net_alloc(trained->in_dim, trained->hidden_dim, trained->out_dim, 1);
    sync_weights_for_eval(trained, &eval_net);

    Matrix row_x = mat_alloc(1, trained->in_dim);
    Matrix row_out = mat_alloc(1, trained->out_dim);

    int correct = 0;
    for (int i = 0; i < x->rows; i++) {
        for (int j = 0; j < x->cols; j++) {
            mat_set(&row_x, 0, j, mat_get(x, i, j));
        }
        net_predict(&eval_net, &row_x, &row_out);
        if (mat_arg_max(&row_out, 0) == mat_arg_max(y, i)) {
            correct++;
        }
    }

    double acc = (100.0 * (double)correct) / (double)x->rows;
    printf("Accuracy: %d/%d (%.2f%%)\n", correct, x->rows, acc);

    mat_free(&row_out);
    mat_free(&row_x);
    net_free(&eval_net);
    return acc;
}

int main(void) {

    const int in_dim = 13;
    const int out_dim = 3;
    const int hidden_dim = 16;
    
    Matrix x_all,y_all;


    int total_rows = load_uci_wine_csv("wine.data", in_dim, out_dim, &x_all, &y_all);
    if (total_rows <= 0) {
        printf("Failed to load wine.data\n");
        return 1;
    }
    Matrix x_train,y_train,x_test,y_test;
    split_train_test(&x_all, &y_all, 0.80, 42, &x_train, &y_train, &x_test, &y_test);
    fit_and_apply_standardization(&x_train, &x_test);
    srand(42);
    Network net = net_alloc(in_dim, hidden_dim, out_dim, x_train.rows);
    net_set_init(&net, INIT_GLOROT);
    net_set_loss(&net, LOSS_SOFTMAX_CE);
    net_set_activation(&net, ACT_TANH);
    net_set_momentum(&net, 0.9);
    net_set_linear_decay(&net, 0.05, 0.005);
    int epochs = 1000;
    printf("======================================================================\n");
    printf("  cnet - Two-Layer Neural Network (C + Matrix + Momentum)\n");
    printf("======================================================================\n\n");
    printf("    Input (13)           Hidden (16, Tanh)          Output (3, Softmax)\n");
    printf("      (o) -------\\            /----- (o) -------\\           /\n");
    printf("      (o) ------- + -------- + ----- (o) ------- + ----- (o)\n");
    printf("       .          X    W1    X        .          X    W2 - (o)\n");
    printf("      (o) -------/            \\----- (o) -------/           \\\n");
    printf("                                                             (o)\n\n");
    printf("  Training (%d epochs, lr: 0.05 -> 0.005, momentum: 0.9)\n", epochs);
    printf("  ----------------------------------------------------------------------\n");


    net_train(&net, &x_train, &y_train, epochs, 0.05, 100);
    printf("  ------------------------------------------------------------\n\n");
    

    printf("\n--- Train Set ---\n");
    evaluate_accuracy(&net, &x_train, &y_train);

    printf("--- Held-Out Test Set ---\n");
    evaluate_accuracy(&net, &x_test, &y_test);

    net_free(&net);
    mat_free(&y_test);
    mat_free(&x_test);
    mat_free(&y_train);
    mat_free(&x_train);
    mat_free(&y_all);
    mat_free(&x_all);
    return 0;
}