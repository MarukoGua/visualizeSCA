#!/bin/bash 
save_dir=aeshd
log=./result/$save_dir/optuna_log.txt

## to run a whole parameter search:
# python ./src/train_search.py --data aeshd \
#     --data_file  ../data/aes_hd \
#     --output_dir ./result/$save_dir \
#     --logging_file $log \
#     --study_name aeshd


# hyper-parameter importance quantification based on the parameter search records
python ./src/param_importance.py --study_name aeshd \
    --search_log_file $log \
    --quantile 0.2 \
    --fix 5.540 \
    --fig_save_path ./result/$save_dir


# to run a training process with searched configuration:
# config_file=./result/${save_dir}/config.json
# python ./src/train.py --data aeshd \
#     --data_file ../data/aes_hd \
#     --config_file ${config_file} \
#     --target_byte 0 \
#     --metric loss \
#     --output_dir ./result/$save_dir \
#     --save_prefix ${save_dir} \
#     --logging_file ./result/$save_dir/train_log.txt \
#     --num_trace_attack 1000 \
#     --num_attack 100 \

# ## to test a trained model:
# config_file=./result/${save_dir}/config.json
# python ./src/test.py --data aeshd \
#     --data_file ../data/aes_hd \
#     --model_file ./result/$save_dir/trained_models/${save_dir}_best.pt \
#     --config_file $config_file \
#     --target_byte 0 \
#     --num_trace_attack 5000 \
#     --num_attack 100 \
#     --output_dir ./result/$save_dir \
#     --save_prefix ${save_dir} \
#     --logging_file ./result/$save_dir/test_log.txt \