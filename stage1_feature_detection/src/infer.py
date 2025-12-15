
def get_predict(config, val_dataset, task_name, order_keys, outputs, labels):
    predictions = {}
    threshold = config.tasks[task_name].probability_threshold
    pred_classes = (outputs[task_name].cpu().numpy() > threshold).astype(int).flatten()

    label_classes = labels[task_name].cpu().numpy().astype(int).flatten()

    label_mapping = val_dataset.label_mappings[task_name]
    class_mapping = {value: key for key, value in label_mapping.items()}
    for i in range(len(order_keys)):
        order_k = order_keys[i].item()
        pred = pred_classes[i]
        label = label_classes[i]
        predictions[order_k] = {'Predict_' + task_name: class_mapping[pred], 
                                'Label_' + task_name: class_mapping[label]}
    return predictions 





def get_predict_size(config, val_dataset, task_name, order_keys, outputs, labels):
    predictions = {}
    label_sizes = labels[task_name].cpu().numpy().flatten().tolist()
    label_sizes = [round(num, 2) for num in label_sizes]

    pred_sizes = outputs[task_name].cpu().numpy().flatten().tolist()
    pred_sizes = [round(num, 2) for num in pred_sizes]

    for i in range(len(order_keys)):
        order_k = order_keys[i].item()
        pred = pred_sizes[i]
        label = label_sizes[i]
        predictions[order_k] = {'Predict_' + task_name: pred, 
                                'Label_' + task_name: label}
    return predictions 



