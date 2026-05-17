library(caret)
library(randomForest)
library(dplyr)
library(ROSE)
library(pROC)
library(corrplot)
library(ggplot2)
library(neuralnet)

#######random forest#########


data<-read.csv("C:\\Users\\ayoub\\Downloads\\diabetes.csv")


data$Insulin[data$Insulin==0]<-"na"
data$SkinThickness[data$SkinThickness==0]<-"na"
data$BloodPressure[data$BloodPressure==0]<-"na"
data$BMI[data$BMI==0]<-"na"
data$Glucose[data$Glucose==0]<-"na"




for (col in 1:ncol(data)) {
  data[[col]]<-as.numeric(data[[col]])
}


summary(data)
colSums(is.na(data))
        
data$Outcome<-as.factor(data$Outcome)


cols<-c("Glucose","BMI","SkinThickness","Insulin","BloodPressure")

for (col in cols){
  data[[col]][is.na(data[[col]])] <- median((data[[col]]), na.rm = TRUE)
}


summary(data)
colSums(is.na(data))

set.seed(42)

train_index<-createDataPartition(data$Outcome, p=0.7,list=FALSE) 
train<-data[train_index,]
test<-data[-train_index,]


model<-randomForest(Outcome ~ . ,data=train,classwt=c("0"=1,"1"=2), proximity=TRUE,mtry=3,ntree=400)
predict<-predict(model,newdata=test)
model
confusionMatrix(predict, test$Outcome)

##########neural network########

data_nn<-data
data_nn$Outcome <- as.numeric(as.character(data_nn$Outcome))
normalize <- function(x) { (x - min(x)) / (max(x) - min(x)) }
data_nn[, -ncol(data_nn)] <- as.data.frame(lapply(data_nn[, -ncol(data_nn)], normalize)) 
train_nn <- data_nn[train_index, ]
test_nn  <- data_nn[-train_index, ]
model_nn <- neuralnet(
  Outcome ~ Pregnancies + Glucose + BloodPressure + SkinThickness +
    Insulin + BMI + DiabetesPedigreeFunction + Age,
  data = train_nn,
  hidden = c(16,8,4),        
  linear.output = FALSE,   
  act.fct = "logistic",    
  threshold = 0.01,       
  stepmax = 1e5            
)

predictions_nn <- compute(model_nn, test_nn[, -ncol(test_nn)])
predicted_class <- ifelse(predictions_nn$net.result >= 0.5, 1, 0)
predicted_class <- as.factor(predicted_class)
test_nn$Outcome <- as.factor(test_nn$Outcome)
confusionMatrix(predicted_class, test_nn$Outcome)

###########plots###########
plot(model)
plot(model_nn)
importance_df <- as.data.frame(importance(model))
importance_df$Variable <- rownames(importance_df)
dev.new()
roc_curve <- roc(test$Outcome, as.numeric(predict))
auc(roc_curve)
roc_nn <- roc(as.numeric(as.character(test_nn$Outcome)), 
              as.numeric(predictions_nn$net.result))
plot(roc_curve, col="blue", main="ROC Curve: RF vs Neural Network")
lines(roc_nn, col="red")
legend("bottomright", c("Random Forest", "Neural Network"), 
       col=c("blue","red"), lwd=2)
auc(roc_nn)
dev.new()
ggplot(importance_df, aes(x=reorder(Variable, MeanDecreaseGini), y=MeanDecreaseGini)) +
  geom_bar(stat="identity", fill="steelblue") +
  coord_flip() +
  labs(title="Variable Importance", x="Feature", y="Mean Decrease Gini")
dev.new()
corrplot(cor(data[,-ncol(data)]), method="color", tl.cex=0.8)
dev.new()
ggplot(data, aes(x=Glucose, fill=Outcome)) +
  geom_histogram(alpha=0.5, position="identity") +
  labs(title="Glucose Distribution by Outcome")
###########test on unseen data############
data2<-read.csv("C:\\Users\\ayoub\\Downloads\\diabetes dataset.csv")
data2$Insulin[data2$Insulin==0]<-"na"
data2$SkinThickness[data2$SkinThickness==0]<-"na"
data2$BloodPressure[data2$BloodPressure==0]<-"na"
data2$BMI[data2$BMI==0]<-"na"
data2$Glucose[data2$Glucose==0]<-"na"
for (col in 1:ncol(data2)) {
  data2[[col]]<-as.numeric(data2[[col]])
}
data2$Outcome<-as.factor(data2$Outcome)
for (col in cols){
  data2[[col]][is.na(data2[[col]])] <- median((data2[[col]]), na.rm = TRUE)
}
predict2<-predict(model,newdata=data2)
confusionMatrix(predict2, data2$Outcome)
