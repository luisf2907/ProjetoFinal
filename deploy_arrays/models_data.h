#ifndef MODELS_DATA_H
#define MODELS_DATA_H

struct ModelEntry { const char* name; const unsigned char* data; unsigned int len; };

extern const ModelEntry g_models[];
extern const int g_num_models;

#endif
