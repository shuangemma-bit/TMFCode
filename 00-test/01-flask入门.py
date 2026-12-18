"""
演示flask入门应用，
如果通过url地址实现访问对应的python函数
需pip install flask
"""

#flask创建web应用
# sendz_file发送文件相应
# render_template渲染模版并返回响应
from flask import Flask, send_file, render_template, app

app = Flask(__name__)

#/代表http://ip
@app.route('/',methods=['GET'])
def predict1():

    #1.返回文本，直接返回
    #return '欢迎访问我的flask页面'
    #2.访问网页，必须和flask代码放在一起
    return render_template('index.html')
    #3.访问文件send_file

#hg是自定义，防止暴露ms.jpg
@app.route('/hg.jpg',methods=['GET'])
def predict2():
    #需要写图片位置，因为没有要求固定位置
    return send_file('imgs/296.jpg',mimetype='image/jpg')

#启动web服务
if __name__=='__main__':

    app.run(host='127.0.0.1',port=5000,debug=True)