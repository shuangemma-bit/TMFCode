#flask服务端，需要先启动，其他的flask服务才能成功访问
#通过flask组建，构建路由+试图函数（这里是预测函数）的服务
from unittest import result

from flask import Flask, request, jsonify
from rf_predict_fun import predict_fun

#创建app应用（对象）
app = Flask(__name__)

@app.route('/predict',methods = ['POST'])
def predict():
    #1.获取用户请求中的数据
    data = request.get_json()
    print(f'data:{data},类型{type(data)}')

    #2.调用预测函数
    result = predict_fun(data)

    #3.返回结果（json形式）
    return jsonify(result)

#启动app应用
if __name__ =='__main__':
    app.run(host='127.0.0.1',port=6666,debug=True)



