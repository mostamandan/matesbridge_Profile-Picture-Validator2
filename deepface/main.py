from deepface import DeepFace
import pandas as pd
import os

def find_celebrities(img_path, db_path, threshold=0.4):
    """
    پیدا کردن سلبریتی‌های مشابه
    threshold: آستانه شباهت (هرچی کمتر باشه، دقیق‌تره)
    """
    try:
        print("در حال جستجو...")
        print(f"مسیر تصویر: {img_path}")
        print(f"مسیر دیتابیس: {db_path}")
        
        # بررسی وجود فایل‌ها
        if not os.path.exists(img_path):
            print("❌ تصویر پیدا نشد!")
            return False
            
        if not os.path.exists(db_path):
            print("❌ پوشه دیتابیس پیدا نشد!")
            return False
        
        # جستجوی چهره‌های مشابه
        results = DeepFace.find(
            img_path=img_path,
            db_path=db_path,
            model_name="VGG-Face",
            detector_backend="opencv",
            enforce_detection=False  # اگر چهره پیدا نشه خطا نمی‌ده
        )
        
        print(f"✅ جستجو انجام شد")
        print(f"نوع نتایج: {type(results)}")
        
        # تحلیل نتایج
        if results and len(results) > 0:
            # اگر لیستی از DataFrame برگردونده شده
            if isinstance(results, list):
                positive_matches = 0
                
                for i, result in enumerate(results):
                    print(f"\n🔍 تحلیل چهره {i+1}:")
                    
                    if isinstance(result, pd.DataFrame) and not result.empty:
                        print("📊 نتایج به صورت DataFrame:")
                        
                        # نمایش ستون‌های موجود
                        print(f"ستون‌ها: {list(result.columns)}")
                        
                        # اگر ستون distance یا identity وجود داشته باشه
                        if 'distance' in result.columns:
                            # فیلتر کردن بر اساس آستانه
                            good_matches = result[result['distance'] <= threshold]
                            if len(good_matches) > 0:
                                print(f"✅ {len(good_matches)} مورد مشابه پیدا شد (آستانه: {threshold})")
                                print(good_matches[['identity', 'distance']].head())
                                positive_matches += len(good_matches)
                            else:
                                print(f"⚠️  چهره پیدا شد اما شباهت کم بود")
                                print("نزدیک‌ترین موارد:")
                                print(result[['identity', 'distance']].head(3))
                        else:
                            print("اطلاعات جزئیات:")
                            print(result.head())
                            
                    elif isinstance(result, list) and len(result) > 0:
                        print("📋 نتایج به صورت لیست:")
                        for item in result[:3]:
                            print(item)
                        positive_matches += 1
                        
                # نتیجه نهایی
                if positive_matches > 0:
                    print(f"\n🎉 نتیجه نهایی: {positive_matches} چهره مشابه پیدا شد ✅")
                    return True
                else:
                    print(f"\n⚠️  چهره پیدا شد اما شباهت کافی نبود ❌")
                    return False
                    
            else:
                print("نتایج خام:")
                print(results)
                # اگر نتایج خام باشن، حداقل یک چهره پیدا شده
                print("✅ حداقل یک چهره شناسایی شد")
                return True
        else:
            print("❌ هیچ چهره‌ای پیدا نشد")
            return False
            
    except Exception as e:
        print(f"❌ خطا در جستجو: {e}")
        return False

def analyze_result(is_positive):
    """تحلیل نتیجه نهایی"""
    if is_positive:
        print("\n" + "="*50)
        print("🎯 نتیجه: مثبت ✅")
        print("چهره(های) مشابه در دیتابیس پیدا شد")
        print("="*50)
    else:
        print("\n" + "="*50)
        print("🎯 نتیجه: منفی ❌")
        print("هیچ چهره مشابهی در دیتابیس پیدا نشد")
        print("="*50)

# استفاده:
result = find_celebrities(
    "Image_fx - 2025-07-03T160941.530.jpg",
    "AgainstRules"
)

# نمایش نتیجه نهایی
analyze_result(result)