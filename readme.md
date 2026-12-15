## AutoProfile ##

This repository provides demonstrations for reproducing the results presented in "AutoProfile: Automated Profiling in Deep Learning-Based Side-Channel Analysis".


### Datasets ###
To download the datasets evaluated in the paper:

1. ASCAD (ASCADf and ASCADr)
    For ASCADf (traces desynchronized with n = 0, 50, 100), follow the instructions at: https://github.com/ANSSI-FR/ASCAD/tree/master/ATMEGA_AES_v1/ATM_AES_v1_fixed_key

    For ASCADr (traces desynchronized with n = 0, 50, 100), follow the instructions at: https://github.com/ANSSI-FR/ASCAD/tree/master/ATMEGA_AES_v1/ATM_AES_v1_variable_key

2. AES_HD
    We use the .npz version available at: http://aisylabdatasets.ewi.tudelft.nl/aes_hd.npz (Source repository: https://github.com/AISyLab/AES_HD)

3. CHES CTF 2018 
    We use the version provided at: https://github.com/CDPA-SCA/Cross-Device-Profiled-Attack/tree/main/Different_Devices/CHES_CTF_2018/Data


### Reproducing the Results ###
To reproduce the results from the paper, follow these steps:

1. Download the required datasets as described above.

2. Clone this repository and navigate to the code directory:
    cd ./autoprofile

3. Check the requirements.txt file to ensure you get all the dependent libraries. To Install all required dependencies:
    pip install -r requirements.txt

4. Run the evaluation scripts. You may need to modify the data_file argument in each script to point to your local dataset directory:

    cd ./autoprofile

    bash ./scripts/run_aeshd.sh 
    bash ./scripts/run_ascad_n0.sh 
    bash ./scripts/run_ascad_n50.sh 
    bash ./scripts/run_ascad_n100.sh 
    bash ./scripts/run_ascad_v1.sh 
    bash ./scripts/run_ascad_v1n50.sh
    bash ./scripts/run_ascad_v1n100.sh  

5. Review the outputs in the ./result/ directory (e.g., model configurations, best checkpoint files, logs, etc.).
