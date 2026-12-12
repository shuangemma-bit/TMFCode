#脚本是验证集上评估bert分类模型性能
import torch
#分类评估报告，f1值，准确率，精确率，召回率
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score,accuracy_score, precision_score,recall_score

#1.定义函数，用于评估模型性能
def model2dev(model,data_loader,device):
    """
    在验证和测试集上评估bert分类模型的性能
    :param model: 分类模型
    :param data_loader: 数据加载器
    :param device: cuda/cpu
    :return: 元组形式（分类报告，f1分数，准确率，精准率，召回率）
    """
    #1.设置模型为评估模式
    model.eval()

    #2.初始化列表。寸预测结果和真实结果标签
    all_preds, all_labels = [], []

    #3.禁用梯度计算，提高效率并减少内存占用
    with torch.no_grad():
        #4.遍历数据加载器，逐批进行预测
        for i, batch in enumerate(tqdm(data_loader, desc='验证集评估中...')):
            #4.1提取逐批数据并移动到指定设备
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            #4.2前向传播，模型预测
            outputs = model(input_ids,attention_mask)

            #4.3获取预测结果
            y_pred_list = torch.argmax(outputs,dim=1)

            #4.4存储预测和真实标签
            all_preds.extend(y_pred_list.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    #5.计算分类报告，f1，准确率，精确率，召回率
    report = classification_report(all_labels,all_preds)
    f1 = f1_score(all_labels,all_preds,average='macro')
    acc = accuracy_score(all_labels,all_preds)
    precision = precision_score(all_labels,all_preds,average='macro')
    recall = recall_score(all_labels,all_preds,average='macro')

    #6.返回元组
    return report, f1, acc, precision, recall
