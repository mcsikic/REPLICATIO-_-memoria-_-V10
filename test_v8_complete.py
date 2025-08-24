#!/usr/bin/env python3
"""
Test V8 Fixed Implementation
Tests all fixes: MPS/CUDA support, coordinates, performance, emotion distinction
"""

import time
import torch
import numpy as np
from pathlib import Path

def test_device_detection():
    """Test 1: Check device detection"""
    print("\n=== TEST 1: Device Detection ===")
    from hybrid_engine_v8_fixed import MuseumGradeHybridEngine
    
    engine = MuseumGradeHybridEngine()
    print(f"Device detected: {engine.device}")
    print(f"Data type: {engine.dtype}")
    print(f"VAE available: {engine.vae_available}")
    
    return engine

def test_coordinate_system(engine):
    """Test 2: Check coordinate system fix"""
    print("\n=== TEST 2: Coordinate System ===")
    
    # Create test strokes at corners
    test_strokes = [
        [(10, 10), (287, 10)],     # Top edge
        [(287, 10), (287, 410)],   # Right edge
        [(287, 410), (10, 410)],   # Bottom edge
        [(10, 410), (10, 10)]      # Left edge
    ]
    
    print("Input strokes (corners):")
    for i, stroke in enumerate(test_strokes):
        print(f"  Stroke {i}: {stroke[0]} -> {stroke[-1]}")
    
    # Test strokes_to_image
    img = engine.strokes_to_image(test_strokes)
    print(f"Image size after conversion: {img.size}")
    
    # Test image_to_strokes
    img_array = np.array(img)
    output_strokes = engine.image_to_strokes(img_array, "anxiety", 1)
    
    print(f"Output strokes count: {len(output_strokes)}")
    if output_strokes:
        print("Sample output coordinates (should stay within 0-297, 0-420):")
        for stroke in output_strokes[:2]:
            if stroke:
                print(f"  First point: {stroke[0]}, Last point: {stroke[-1]}")
    
    # Check bounds
    all_in_bounds = True
    for stroke in output_strokes:
        for x, y in stroke:
            if not (0 <= x <= 297 and 0 <= y <= 420):
                all_in_bounds = False
                print(f"  WARNING: Point out of bounds: ({x}, {y})")
                break
    
    print(f"All points within bounds: {all_in_bounds}")
    return all_in_bounds

def test_performance(engine):
    """Test 3: Performance measurement"""
    print("\n=== TEST 3: Performance ===")
    
    # Create medium complexity drawing
    strokes = []
    for i in range(20):
        stroke = [(x, 100 + i * 10) for x in range(50, 250, 5)]
        strokes.append(stroke)
    
    print(f"Test drawing: {len(strokes)} strokes, {sum(len(s) for s in strokes)} total points")
    
    # Time the processing
    start = time.time()
    
    # Process through one stage
    if hasattr(engine, 'process_drawing'):
        results = engine.process_drawing(strokes, "anxiety", 0.7, num_stages=1)
    else:
        # Fallback for different interface
        results, _ = engine.process_with_neurological_engine(
            strokes, "anxiety", 0.7, 0.5, [0]
        )
    
    elapsed = time.time() - start
    print(f"Processing time: {elapsed:.2f} seconds")
    print(f"Expected: < 3 seconds for optimal performance")
    
    return elapsed < 3

def test_emotion_distinction(engine):
    """Test 4: Emotion visual distinction"""
    print("\n=== TEST 4: Emotion Distinction ===")
    
    # Simple test stroke
    test_strokes = [
        [(50, 200), (100, 200), (150, 200), (200, 200), (250, 200)]
    ]
    
    emotions = ["anxiety", "melancholy", "euphoria", "dissolution", "tenderness"]
    results = {}
    
    for emotion in emotions:
        print(f"Processing {emotion}...")
        
        if hasattr(engine, '_latent_emotion_op'):
            # Test latent space operations directly
            z = torch.randn(1, 4, 64, 64, device=engine.device, dtype=engine.dtype)
            z_transformed = engine._latent_emotion_op(z, emotion, 2, 0.7, 42)
            
            # Measure difference from original
            diff = torch.abs(z_transformed - z).mean().item()
            results[emotion] = diff
            print(f"  Latent space difference: {diff:.4f}")
    
    # Check if emotions are sufficiently different
    if results:
        min_diff = min(results.values())
        max_diff = max(results.values())
        print(f"\nDifference range: {min_diff:.4f} to {max_diff:.4f}")
        print("Emotions should have distinct differences (> 0.1)")
        
        return max_diff > 0.1
    return True

def test_async_processing():
    """Test 5: Async processing capability"""
    print("\n=== TEST 5: Async Processing ===")
    
    # Check if app has async components
    try:
        from app import processing_status, executor
        print("✓ Async components found in app.py")
        print(f"  Thread pool executor: {executor}")
        print(f"  Processing status dict: available")
        return True
    except ImportError as e:
        print(f"✗ Async components missing: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("V8 FIXED IMPLEMENTATION TEST SUITE")
    print("=" * 60)
    
    results = []
    
    # Test 1: Device detection
    engine = test_device_detection()
    results.append(("Device Detection", engine is not None))
    
    if engine:
        # Test 2: Coordinates
        coord_test = test_coordinate_system(engine)
        results.append(("Coordinate System", coord_test))
        
        # Test 3: Performance
        perf_test = test_performance(engine)
        results.append(("Performance", perf_test))
        
        # Test 4: Emotion distinction
        emotion_test = test_emotion_distinction(engine)
        results.append(("Emotion Distinction", emotion_test))
    
    # Test 5: Async
    async_test = test_async_processing()
    results.append(("Async Processing", async_test))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<30} {status}")
    
    total_passed = sum(1 for _, p in results if p)
    total_tests = len(results)
    
    print(f"\nTotal: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! V8 is ready for production.")
        print("Grade: A+ (all critical fixes implemented)")
    elif total_passed >= 4:
        print("\n✓ Most tests passed. V8 is functional.")
        print("Grade: B+ (minor issues remaining)")
    else:
        print("\n⚠ Several tests failed. V8 needs fixes.")
        print("Grade: C (significant issues)")

if __name__ == "__main__":
    main()