%% ===============================================================
%  PART 1 — SETUP & DATA LOADING
%% ===============================================================
clc; clear; close all

datasetPath = "D:\DNN PROJECT";

trainPath = fullfile(datasetPath,"Training");
testPath  = fullfile(datasetPath,"Testing");

if ~exist(trainPath,'dir')
    error("Training folder not found");
end
if ~exist(testPath,'dir')
    error("Testing folder not found");
end

fprintf("Loading Training Data...\n");

%% ===============================================================
%  LOAD TRAINING DATA
%% ===============================================================
rawTrain = imageDatastore(trainPath, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames', ...
    'FileExtensions',{'.jpg','.jpeg','.png','.bmp'});

disp("Training Data Count:");
disp(countEachLabel(rawTrain));

%% ===============================================================
%  BALANCE TRAINING DATA
%% ===============================================================
tbl = countEachLabel(rawTrain);
minCount = min(tbl.Count);
imdsTrain = splitEachLabel(rawTrain,minCount,'randomized');

%% ===============================================================
%  LOAD TEST DATA
%% ===============================================================
imdsTest = imageDatastore(testPath, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames', ...
    'FileExtensions',{'.jpg','.jpeg','.png','.bmp'});

disp("Testing Data Count:");
disp(countEachLabel(imdsTest));

%% ===============================================================
%  PREPROCESSING (GRAYSCALE CONSISTENCY)
%% ===============================================================
inputSize = [32 32 1];

augTrain = augmentedImageDatastore(inputSize,imdsTrain, ...
    'ColorPreprocessing','rgb2gray');

augTest  = augmentedImageDatastore(inputSize,imdsTest, ...
    'ColorPreprocessing','rgb2gray');

%% ===============================================================
%  PART 2 — LENET-5 ARCHITECTURE 
%% ===============================================================
numClasses = numel(categories(imdsTrain.Labels));

layers = [
    imageInputLayer(inputSize, Name="input")

    convolution2dLayer(5,6,Padding="same",Name="conv1")
    reluLayer(Name="relu1")
    averagePooling2dLayer(2,Stride=2,Name="pool1")

    convolution2dLayer(5,16,Padding=0,Name="conv2")
    reluLayer(Name="relu2")
    averagePooling2dLayer(2,Stride=2,Name="pool2")

    fullyConnectedLayer(120,Name="fc1")
    reluLayer(Name="relu3")

    fullyConnectedLayer(84,Name="fc2")
    reluLayer(Name="relu4")

    fullyConnectedLayer(numClasses,Name="fc3")
    softmaxLayer(Name="softmax")
    classificationLayer(Name="output")
];

%% ===============================================================
%  PART 3 — TRAINING OPTIONS 
%% ===============================================================
options = trainingOptions("sgdm", ...
    InitialLearnRate=0.0005, ...
    MaxEpochs=35, ...
    MiniBatchSize=64, ...
    Shuffle="every-epoch", ...
    ValidationData=augTest, ...
    ValidationFrequency=30, ...
    Plots="training-progress", ...
    Verbose=false);

%% ===============================================================
%  PART 4 — LOAD OR TRAIN MODEL
%% ===============================================================
modelFile = fullfile(datasetPath,"BrainTumorLeNetModel.mat");

if exist(modelFile,"file")
    fprintf("\nLoading saved model...\n");
    load(modelFile,"net","info");

    figure("Name","Training History");
    subplot(2,1,1);
    plot(info.TrainingAccuracy,'LineWidth',1.5);
    title("Training Accuracy"); grid on;

    subplot(2,1,2);
    plot(info.TrainingLoss,'LineWidth',1.5);
    title("Training Loss"); grid on;
else
    fprintf("\nTraining model...\n");
    [net,info] = trainNetwork(augTrain,layers,options);
    save(modelFile,"net","info");
end

%% ===============================================================
%  PART 5 — TEST ACCURACY + METRICS
%% ===============================================================
predLabels = classify(net,augTest);
trueLabels = imdsTest.Labels;

accuracy = mean(predLabels==trueLabels)*100;
fprintf("\nFINAL TEST ACCURACY = %.2f%%\n",accuracy);

C = confusionmat(trueLabels,predLabels);
classNames = categories(trueLabels);

fprintf("\n================ METRICS ================\n");
for i = 1:numel(classNames)
    TP = C(i,i);
    FN = sum(C(i,:)) - TP;
    FP = sum(C(:,i)) - TP;
    TN = sum(C(:)) - TP - FN - FP;

    precision = TP/(TP+FP+eps);
    recall    = TP/(TP+FN+eps);
    f1        = 2*(precision*recall)/(precision+recall+eps);
    spec      = TN/(TN+FP+eps);

    fprintf("\nClass: %s\n",classNames{i});
    fprintf("Precision   : %.2f%%\n",precision*100);
    fprintf("Recall      : %.2f%%\n",recall*100);
    fprintf("F1 Score    : %.2f%%\n",f1*100);
    fprintf("Specificity : %.2f%%\n",spec*100);
end

figure;
confusionchart(trueLabels,predLabels);
title(sprintf("Confusion Matrix — Accuracy %.2f%%",accuracy));

%% ===============================================================
%  PART 6 — TEST MRI IMAGES 
%% ===============================================================
disp("Select MRI images for testing...");
pause;

[fnames,fpath] = uigetfile({'*.jpg;*.png;*.bmp'}, ...
    'Select MRI Images','MultiSelect','on');

if isequal(fnames,0), return; end
if ischar(fnames), fnames={fnames}; end

for k = 1:length(fnames)
    originalImg = imread(fullfile(fpath,fnames{k}));

    img = imresize(originalImg,inputSize(1:2));
    if ndims(img)==3
        img = img(:,:,1);
    end

    img4D = reshape(img,[32 32 1 1]);

    [label,score] = classify(net,img4D);
    confidence = max(score)*100;

    figure; imshow(originalImg,[]);
    if lower(string(label))=="notumor"
        title({fnames{k},"NO TUMOR DETECTED", ...
            sprintf("Confidence: %.2f%%",confidence)}, ...
            'Color','g','FontSize',14);
    else
        title({fnames{k},"TUMOR DETECTED: "+string(label), ...
            sprintf("Confidence: %.2f%%",confidence)}, ...
            'Color','r','FontSize',14);
    end
end
