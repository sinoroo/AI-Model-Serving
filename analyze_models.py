#!/usr/bin/env python
"""
Standalone script to analyze models and update model_specs.json.
Usage:
    python analyze_models.py              # Analyze models in ./models directory
    python analyze_models.py --help       # Show help
    python analyze_models.py --dir ./path/to/models  # Specify custom directory
"""

import argparse
import sys
from pathlib import Path

# Ensure app module is importable
sys.path.insert(0, str(Path(__file__).parent))

from app.model_analyzer import ModelAnalyzer


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze pickle-based ML models and update model_specs.json"
    )
    parser.add_argument(
        "--dir",
        default="./models",
        help="Directory containing model files (default: ./models)"
    )
    parser.add_argument(
        "--output",
        default="./models/model_specs.json",
        help="Output file path (default: ./models/model_specs.json)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed information"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🤖 AI 모델 분석기 - Model Analyzer")
    print("="*60)
    
    # Analyze models
    print(f"\n📂 모델 디렉토리: {args.dir}")
    try:
        specs = ModelAnalyzer.analyze_models_in_directory(args.dir)
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return 1
    
    if not specs:
        print("⚠️  분석할 모델이 없습니다.")
        print("\n💡 팁: models 폴더에 *_model.pkl 형식의 파일을 추가하세요.")
        return 0
    
    # Print specs if verbose
    if args.verbose:
        ModelAnalyzer.print_specs(specs)
    
    # Update model_specs.json
    print(f"\n💾 저장 중: {args.output}")
    success = ModelAnalyzer.update_model_specs(specs, args.output)
    
    if success:
        print(f"\n✅ 완료! {len(specs)}개 모델 분석됨")
        return 0
    else:
        print("\n❌ 업데이트 실패")
        return 1


if __name__ == "__main__":
    sys.exit(main())
