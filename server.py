import numpy as np
from flask import *
import base64
import io
from SimpleConvNetwork import *

app = Flask(__name__)
network = SimpleConvNetwork()
network.load_params("params.pkl")


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    image_data = base64.b64decode(data['image'].split(',')[1])
    image = Image.open(io.BytesIO(image_data))
    image.thumbnail((28, 28))

    with open("img.pkl", "wb") as f:
        pkl.dump(image, f)

    x: np.ndarray = np.array(image)
    x = np.sum(x, axis=2)

    x_shape = x.shape
    x = x.flatten()
    x_max = np.max(x)
    x_min = np.min(x)
    x = (x - x_min) / (x_max - x_min)

    x = x.reshape((1, 1) + x_shape)

    y = network.predict(x, show_plot=False)

    exp_y = np.exp(y)
    y = exp_y / np.sum(exp_y, axis=1)

    print(y)
    # 将可信度和结果按照可信度从高到低排序后整理成列表返回
    result = []
    for i in range(10):
        result.append((i, y[0][i]))
    result.sort(key=lambda x: x[1], reverse=True)
    print(result)
    return jsonify(result)

    # res = np.argmax(y, axis=1)
    # res = int(res[0])
    # print(f"result: {res}, prob: {y[0][res]}")
    #
    # return jsonify({"result": res, "result_res": float(y[0][res])})

    # x = np.array(image).flatten()
    # print(x.shape)
    # y = network.predict(x, show_plot=True)
    # res = np.argmax(y)
    # print(y, res)
    # return jsonify({'predict': res})


if __name__ == '__main__':
    app.run(debug=True)
