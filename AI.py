import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Установка стиля для графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ReviewAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.sentiment_model = MultinomialNB()
        self.aspect_keywords = {
            'качество': ['качество', 'качественный', 'брак', 'дефект', 'плохой'],
            'цена': ['цена', 'дорого', 'дешево', 'стоимость', 'переплата'],
            'сервис': ['обслуживание', 'персонал', 'сервис', 'менеджер', 'консультант'],
            'доставка': ['доставка', 'курьер', 'привезли', 'получил', 'отправка']
        }
        
    def preprocess_text(self, text):
        """Предобработка текста"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def train(self, reviews, labels):
        """Обучение модели на размеченных данных"""
        processed_reviews = [self.preprocess_text(r) for r in reviews]
        X = self.vectorizer.fit_transform(processed_reviews)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )
        
        self.sentiment_model.fit(X_train, y_train)
        
        y_pred = self.sentiment_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Точность модели: {accuracy:.2%}")
        print("\nОтчет по классификации:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Негативный', 'Позитивный']))
        
        return accuracy
    
    def analyze_sentiment(self, review):
        """Определение тональности отзыва"""
        processed = self.preprocess_text(review)
        X = self.vectorizer.transform([processed])
        prediction = self.sentiment_model.predict(X)[0]
        probability = self.sentiment_model.predict_proba(X)[0]
        
        return {
            'sentiment': 'позитивный' if prediction == 1 else 'негативный',
            'confidence': max(probability)
        }
    
    def extract_aspects(self, review):
        """Извлечение упоминаемых аспектов"""
        processed = self.preprocess_text(review)
        found_aspects = []
        
        for aspect, keywords in self.aspect_keywords.items():
            for keyword in keywords:
                if keyword in processed:
                    found_aspects.append(aspect)
                    break
        
        return found_aspects
    
    def generate_recommendations(self, reviews_df):
        """Генерация рекомендаций на основе анализа"""
        negative_reviews = reviews_df[reviews_df['sentiment'] == 'негативный']
        
        if len(negative_reviews) == 0:
            return ["Отлично! Негативных отзывов не обнаружено."]
        
        aspect_counts = Counter()
        for aspects in negative_reviews['aspects']:
            aspect_counts.update(aspects)
        
        recommendations = []
        recommendations.append(f"Обнаружено {len(negative_reviews)} негативных отзывов из {len(reviews_df)} проанализированных.")
        
        if aspect_counts:
            recommendations.append("\nПриоритетные области для улучшения:")
            for aspect, count in aspect_counts.most_common(3):
                percentage = (count / len(negative_reviews)) * 100
                recommendations.append(f"  • {aspect.capitalize()}: {count} упоминаний ({percentage:.1f}% негативных отзывов)")
        
        return recommendations
    
    def visualize_results(self, reviews_df):
        """Визуализация результатов анализа"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Анализ отзывов клиентов', fontsize=16, fontweight='bold')
        
        # 1. Распределение тональности
        sentiment_counts = reviews_df['sentiment'].value_counts()
        colors = ['#ff6b6b' if s == 'негативный' else '#51cf66' for s in sentiment_counts.index]
        axes[0, 0].bar(sentiment_counts.index, sentiment_counts.values, color=colors, alpha=0.7)
        axes[0, 0].set_title('Распределение тональности отзывов')
        axes[0, 0].set_ylabel('Количество отзывов')
        
        # 2. Средняя уверенность модели
        avg_confidence = reviews_df.groupby('sentiment')['confidence'].mean()
        axes[0, 1].barh(avg_confidence.index, avg_confidence.values, color=colors, alpha=0.7)
        axes[0, 1].set_title('Средняя уверенность модели')
        axes[0, 1].set_xlabel('Уверенность')
        axes[0, 1].set_xlim(0, 1)
        
        # 3. Топ аспектов в негативных отзывах
        negative_aspects = []
        for aspects in reviews_df[reviews_df['sentiment'] == 'негативный']['aspects']:
            negative_aspects.extend(aspects)
        
        if negative_aspects:
            aspect_counts = Counter(negative_aspects).most_common(5)
            aspects, counts = zip(*aspect_counts)
            axes[1, 0].bar(aspects, counts, color='#ff6b6b', alpha=0.7)
            axes[1, 0].set_title('Проблемные аспекты (негативные отзывы)')
            axes[1, 0].set_ylabel('Количество упоминаний')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Процентное соотношение
        sentiment_pct = reviews_df['sentiment'].value_counts(normalize=True) * 100
        axes[1, 1].pie(sentiment_pct.values, labels=sentiment_pct.index, autopct='%1.1f%%',
                       colors=colors, startangle=90)
        axes[1, 1].set_title('Процентное соотношение')
        
        plt.tight_layout()
        plt.savefig('review_analysis.png', dpi=300, bbox_inches='tight')
        print("\nГрафики сохранены в файл 'review_analysis.png'")
        plt.show()


# Пример использования системы
if __name__ == "__main__":
    print("=" * 60)
    print("СИСТЕМА ИНТЕЛЛЕКТУАЛЬНОГО АНАЛИЗА ОТЗЫВОВ")
    print("=" * 60)
    
    # Обучающие данные (примеры)
    training_reviews = [
        "Отличный товар, очень доволен покупкой!",
        "Качество ужасное, деньги на ветер",
        "Быстрая доставка, все понравилось",
        "Обслуживание отвратительное, больше не вернусь",
        "Прекрасное соотношение цены и качества",
        "Дорого и плохое качество",
        "Рекомендую всем, отличный сервис",
        "Курьер опоздал на два часа",
        "Товар соответствует описанию, спасибо",
        "Бракованный товар, очень разочарован"
    ]
    
    training_labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = позитивный, 0 = негативный
    
    # Создание и обучение анализатора
    analyzer = ReviewAnalyzer()
    print("\n[1] Обучение модели...\n")
    accuracy = analyzer.train(training_reviews, training_labels)
    
    # Тестовые отзывы для анализа
    test_reviews = [
        "Товар превзошел все ожидания, качество на высоте!",
        "Ужасное качество, цена завышена, разочарован",
        "Доставка быстрая, но упаковка повреждена",
        "Отличный сервис, персонал вежливый и профессиональный",
        "Не рекомендую, качество не соответствует цене",
        "Хорошая цена, но доставка задержалась",
    ]
    
    print("\n[2] Анализ новых отзывов...\n")
    results = []
    
    for i, review in enumerate(test_reviews, 1):
        sentiment_info = analyzer.analyze_sentiment(review)
        aspects = analyzer.extract_aspects(review)
        
        results.append({
            'review': review,
            'sentiment': sentiment_info['sentiment'],
            'confidence': sentiment_info['confidence'],
            'aspects': aspects
        })
        
        print(f"Отзыв #{i}: {review[:50]}...")
        print(f"  Тональность: {sentiment_info['sentiment'].upper()} "
              f"(уверенность: {sentiment_info['confidence']:.2%})")
        print(f"  Аспекты: {', '.join(aspects) if aspects else 'не определены'}")
        print()
    
    # Создание DataFrame с результатами
    results_df = pd.DataFrame(results)
    
    # Генерация рекомендаций
    print("\n[3] Рекомендации на основе анализа:\n")
    recommendations = analyzer.generate_recommendations(results_df)
    for rec in recommendations:
        print(rec)
    
    # Визуализация
    print("\n[4] Создание визуализаций...\n")
    analyzer.visualize_results(results_df)
    
    print("\n" + "=" * 60)
    print("АНАЛИЗ ЗАВЕРШЕН")
    print("=" * 60)