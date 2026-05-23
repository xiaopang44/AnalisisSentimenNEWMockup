# app.py

from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

from preprocessing import preprocessing_text, preprocessing_single_text

# =====================================================
# INISIALISASI
# =====================================================

app = Flask(__name__)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load('model_svm_70.pkl')

# =====================================================
# FOLDER UPLOAD
# =====================================================

UPLOAD_FOLDER = 'uploads'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# buat folder upload jika belum ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# VARIABLE GLOBAL
# =====================================================

csv_path_global = None
nama_file_global = None

# =====================================================
# ROUTE HOME
# =====================================================

@app.route('/')

def home():

    return render_template(

        'index.html'

    )

# =====================================================
# ROUTE ANALISIS TEXT
# =====================================================

@app.route('/analisis', methods=['GET', 'POST'])

def analisis():

    hasil = None

    input_user = ""

    # =============================================
    # JIKA FORM DI SUBMIT
    # =============================================

    if request.method == 'POST':

        input_user = request.form['text']

        # =========================================
        # PREPROCESSING TEXT
        # =========================================

        text_bersih = preprocessing_single_text(

            input_user

        )

        # =========================================
        # PREDIKSI MODEL
        # =========================================

        prediksi = model.predict(

            [text_bersih]

        )

        # =========================================
        # UBAH LABEL
        # =========================================

        if prediksi[0] == 1:

            hasil = 'Positif'

        else:

            hasil = 'Negatif'

    # =============================================
    # RENDER HTML
    # =============================================

    return render_template(

        'analisis.html',

        hasil=hasil,

        input_user=input_user

    )

# =====================================================
# ROUTE ANALISIS FILE
# =====================================================

@app.route('/analisis-file', methods=['GET', 'POST'])

def analisis_file():

    global csv_path_global
    global nama_file_global

    dataset_tampil = []

    # =============================================
    # POST
    # =============================================

    if request.method == 'POST':

        # =========================================
        # UPLOAD FILE
        # =========================================

        file = request.files.get('file')

        if file and file.filename != '':

            if file.filename.endswith('.csv'):

                nama_file_global = file.filename

                csv_path_global = os.path.join(

                    app.config['UPLOAD_FOLDER'],

                    nama_file_global

                )

                file.save(csv_path_global)

        # =========================================
        # LOAD DATASET
        # =========================================

        if csv_path_global and os.path.exists(csv_path_global):

            df = pd.read_csv(

                csv_path_global,

                sep=';',

                encoding='latin1',

                engine='python'

            )

            # =====================================
            # PREPROCESSING
            # =====================================

            df = preprocessing_text(df)

            # =====================================
            # PREDIKSI MODEL
            # =====================================

            prediksi = model.predict(

                df['Stemming']

            )

            # =====================================
            # UBAH LABEL
            # =====================================

            hasil_sentimen = []

            for p in prediksi:

                if p == 1:

                    hasil_sentimen.append(

                        'Positif'

                    )

                else:

                    hasil_sentimen.append(

                        'Negatif'

                    )

            # =====================================
            # SIMPAN KE DATAFRAME
            # =====================================

            df['Sentiment'] = hasil_sentimen

            # =====================================
            # KIRIM KE HTML
            # =====================================

            dataset_tampil = df.to_dict(

                orient='records'

            )

    # =============================================
    # RENDER HTML
    # =============================================

    return render_template(

        'analisisFile.html',

        dataset=dataset_tampil,

        nama_file=nama_file_global

    )

# =====================================================
# RUN FLASK
# =====================================================

if __name__ == '__main__':

    app.run(debug=True)