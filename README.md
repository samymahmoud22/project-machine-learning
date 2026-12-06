# 🌿 Project Machine Learning: Smart Botanical Species Classification, Multi-Model Benchmarking & AgriTech ROI Suite

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-5%20Models-F7931E?logo=scikitlearn&logoColor=white)
![GUI](https://img.shields.io/badge/Desktop%20GUI-CustomTkinter-2b8a3e)
![Accuracy](https://img.shields.io/badge/5--Fold%20CV%20Accuracy-97.33%25-brightgreen)
![ROI](https://img.shields.io/badge/Simulated%20AgriTech%20ROI-1777%25-gold)

**Course:** Machine Learning 2026 — Computer Science Department (MET)  
**Supervisor:** Assoc. Prof. Mohamed Abd Elfattah  
**Developer:** Samy Mahmoud ([@samymahmoud22](https://github.com/samymahmoud22))

---

## 📌 نظرة عامة على المشروع (Project Overview)

نظام ذكاء اصطناعي تطبيقي متكامل للتصنيف المورفولوجي للفصائل النباتية (**Iris Setosa**, **Iris Versicolor**, **Iris Virginica**) ومقارنة **5 خوارزميات تعلم آلي خاضع للإشراف**، مزود بواجهة سطح مكتب تفاعلية ثنائية اللغة (**CustomTkinter v2.0**) وحاسبة جدوى اقتصادية واستثمارية لقطاعات التكنولوجيا الزراعية (**AgriTech**) ومراقبة الجودة الدوائية والعطرية.

### ✨ أهم المميزات (Key Features)
- **مقارنة معيارية شاملة لـ 5 نماذج ذكاء اصطناعي:** `Random Forest`, `Decision Tree (Gini)`, `K-Nearest Neighbors (KNN)`, `Logistic Regression`, `Gaussian Naïve Bayes`.
- **واجهة مستخدم تفاعلية سهلة (Bilingual GUI):** دعم الإدخال بالمؤشرات المنزلقة (`Sliders`) أو الكتابة الرقمية المباشرة، أزرار عينات قياسية وعشوائية، وعرض **تصويت النماذج الخمسة معاً (`All-Model Consensus`)** لحظياً.
- **معرض رسوم بيانية مدمج (8 High-Res Diagrams):** توليد واستعراض 8 لوحات تحليلية بدقة `300 DPI`.
- **محاكي الجدوى الاقتصادية والعائد الاستثماري (`ROI & Stakeholder Simulator`):** حساب الوفر المالي السنوي وفترة استرداد رأس المال مقارنة بالفرز اليدوي التقليدي.
- **توثيق أكاديمي وتقني متكامل:** تقرير رسمي بصيغة Word (`ML_Project_Report.docx`) + دفتر جوبيتر (`Iris_Classification_Project.ipynb`) + اختبارات فحص آلية (`test_ml.py`).

---

## 📊 مقاييس الأداء الشاملة (Benchmarking Metrics)

تم التدريب والتقييم باستخدام تقسيم طبقي متوازن (**80% Train / 20% Test**) مع التحقق المتقاطع (**5-Fold Stratified Cross-Validation**):

| Model Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | ROC-AUC (OvR) | Log-Loss | 5-Fold CV (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | **98.83%** | 0.145 | **96.00% ± 3.89%** |
| **Gaussian Naïve Bayes** | **96.67%** | **96.97%** | **96.67%** | **96.66%** | **99.00%** | 0.114 | **94.67% ± 4.00%** |
| **K-Nearest Neighbors (KNN)** | 93.33% | 94.44% | 93.33% | 93.27% | **99.33%** | 0.102 | **97.33% ± 2.49%** |
| **Logistic Regression** | 93.33% | 93.33% | 93.33% | 93.33% | **99.67%** | 0.168 | **95.33% ± 4.52%** |
| **Decision Tree (Gini)** | 93.33% | 93.33% | 93.33% | 93.33% | 97.33% | 0.219 | **95.33% ± 3.40%** |

---

## 🖼️ الرسومات البيانية واللوحات التحليلية (Visualizations Showcase)

### 1. المقارنة المعيارية للنماذج الخمسة (Multi-Model Benchmarking)
![Model Benchmarking](visualizations/model_benchmarking.png)

### 2. حدود الفصل الهندسية ثنائية الأبعاد (2D Decision Boundaries)
![Decision Boundaries](visualizations/decision_boundaries_2d.png)

### 3. منحنيات ROC-AUC والمحاكاة الاقتصادية (ROC Curves & Economic ROI)
![Economic ROI and ROC](visualizations/economic_roi_and_roc.png)

### 4. هيكل شجرة القرار وقواعد التقسيم (Decision Tree Architecture)
![Decision Tree Architecture](visualizations/decision_tree_architecture.png)

### 5. مصفوفات الالتباس لجميع النماذج (Confusion Matrices)
![Confusion Matrices](visualizations/confusion_matrices.png)

### 6. أهمية الخصائص المورفولوجية وتوزيع البيانات (Feature Importance & EDA)
| Feature Importance | Correlation Matrix |
| :---: | :---: |
| ![Feature Importance](visualizations/feature_importance.png) | ![Correlation Heatmap](visualizations/correlation_heatmap.png) |

![Feature Distributions](visualizations/feature_distributions.png)

---

## 💰 البعد الاقتصادي والاستثماري وأصحاب المصلحة (Economic, ROI & Stakeholders)

عند محاكاة خط فرز ومراقبة جودة يفحص **50,000 عينة نباتية سنوياً** في المشاتل التجارية أو مصانع المستخلصات الدوائية والعطرية:

| المؤشر التشغيلي والمالي | الفرز البشري التقليدي | النظام الذكي المؤتمت (ML) | الأثر المحقق |
| :--- | :---: | :---: | :---: |
| **معدل خطأ الفرز والخلط** | ~14.0% | **3.33%** | خفض الفاقد والأخطاء بنسبة **76.2%** |
| **التكلفة السنوية الإجمالية (عمالة + فاقد)** | $106,500 | **$22,000** | **وفر سنوي صافي: $84,500 (-79.3%)** |
| **التكلفة الرأسمالية للتجهيز (CAPEX)** | — | $4,500 | استثمار تقني منخفض التكلفة |
| **العائد على الاستثمار في السنة الأولى (ROI)** | — | **1,777.8%** | **فترة استرداد أقل من شهر واحد** |

### 👥 أصحاب المصلحة المستفيدون (Stakeholders)
1. **المستثمرون وملاك المشاتل التجارية (`Agribusiness Investors`):** خفض تكاليف التشغيل والهدر وتعظيم هامش الربح الصافي.
2. **شركات الأدوية ومستحضرات التجميل الطبيعية (`Pharma & Essential Oil QC`):** ضمان نقاء السلالات النباتية ومنع تلف الدفعات الإنتاجية.
3. **المهندسون الزراعيون وفرق مراقبة الجودة (`Agronomists & QC Operators`):** واجهة تفاعلية فورية سهلة الاستخدام بدون كتابة كود.
4. **المؤسسات الأكاديمية والبحثية (`Academic & R&D Centers`):** نموذج تطبيقي يربط خوارزميات تعلم الآلة بدراسات الجدوى الصناعية.

---

## 📁 هيكل ملفات المستودع (Repository Structure)

```text
project-machine-learning/
├── main.py                           # المشغل الموحد للمشروع (GUI / CLI / Report / Tests)
├── ml_engine.py                      # المحرك الأساسي لتدريب النماذج والمقاييس والجدوى الاقتصادية
├── ml_gui.py                         # تطبيق سطح المكتب التفاعلي ثنائي اللغة (CustomTkinter v2.0)
├── generate_ml_report.py             # مولد التقرير الأكاديمي والجدوى الاقتصادية (.docx)
├── ML_Project_Report.docx            # التقرير الأكاديمي الكامل الجاهز للطباعة والتسليم
├── Iris_Classification_Project.ipynb # دفتر Jupyter التفاعلي للتطبيق المعملي
├── test_ml.py                        # اختبارات التحقق الآلية الشاملة (Unit Tests)
├── Run_Project.bat                   # تشغيل سريع بضغطة واحدة على Windows
├── LinkedIn_Posts_Portfolio.md       # منشورات LinkedIn جاهزة للنشر
├── requirements.txt                  # المكتبات البرمجية المطلوبة
└── visualizations/                   # 8 رسومات بيانية عالية الدقة + ملفات المقاييس (CSV/JSON)
```

---

## 🚀 طريقة التثبيت والتشغيل (Quick Start)

```bash
# 1. استنساخ المستودع
git clone https://github.com/samymahmoud22/project-machine-learning.git
cd project-machine-learning

# 2. تثبيت المكتبات المطلوبة
pip install -r requirements.txt

# 3. تشغيل الواجهة الرسومية التفاعلية (Desktop GUI)
python main.py

# أو لعرض نتائج التدريب والمقاييس والجدوى الاقتصادية في الطرفية:
python main.py --train

# أو لتشغيل الاختبارات الآلية:
python main.py --test
```
