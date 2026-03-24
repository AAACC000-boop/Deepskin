# -*- coding: utf-8 -*-
"""
Tests for deepskin.constants module.
"""

import numpy as np
import pytest

from deepskin import constants
from deepskin.constants import (
    IMG_SIZE,
    GREEN_COLOR_CODE,
    ORANGE_COLOR_CODE,
    VIOLET_COLOR_CODE,
    RED_COLOR_CODE,
    RESET_COLOR_CODE,
    CRLF,
    Deepskin_CENTER,
    Deepskin_SCALE,
    Deepskin_PWAT_PARAMS,
    Deepskin_PWAT_BIAS,
)


class TestConstants:
    """Tests for basic constants."""
    
    def test_img_size_is_int(self):
        """Test that IMG_SIZE is a positive integer."""
        assert isinstance(IMG_SIZE, int)
        assert IMG_SIZE > 0
        
    def test_color_codes_are_strings(self):
        """Test that color codes are strings."""
        assert isinstance(GREEN_COLOR_CODE, str)
        assert isinstance(ORANGE_COLOR_CODE, str)
        assert isinstance(VIOLET_COLOR_CODE, str)
        assert isinstance(RED_COLOR_CODE, str)
        assert isinstance(RESET_COLOR_CODE, str)
        
    def test_color_codes_start_with_escape(self):
        """Test that color codes start with ANSI escape sequence."""
        assert GREEN_COLOR_CODE.startswith('\033[')
        assert RED_COLOR_CODE.startswith('\033[')
        assert RESET_COLOR_CODE.startswith('\033[')
        
    def test_crlf_is_string(self):
        """Test that CRLF is a string."""
        assert isinstance(CRLF, str)


class TestDeepskinCenter:
    """Tests for Deepskin_CENTER constant."""
    
    def test_center_is_dict(self):
        """Test that Deepskin_CENTER is a dictionary."""
        assert isinstance(Deepskin_CENTER, dict)
        
    def test_center_values_are_numeric(self):
        """Test that all center values are numeric."""
        for key, value in Deepskin_CENTER.items():
            assert isinstance(value, (int, float, np.number)), f"{key} is not numeric"
            
    def test_center_has_wound_features(self):
        """Test that center has wound features (w_ prefix)."""
        wound_keys = [k for k in Deepskin_CENTER.keys() if k.startswith('w_')]
        assert len(wound_keys) > 0
        
    def test_center_has_periwound_features(self):
        """Test that center has peri-wound features (p_ prefix)."""
        periwound_keys = [k for k in Deepskin_CENTER.keys() if k.startswith('p_')]
        assert len(periwound_keys) > 0
        
    def test_center_has_haralick_features(self):
        """Test that center has Haralick features."""
        haralick_keys = [k for k in Deepskin_CENTER.keys() if 'haralick' in k]
        assert len(haralick_keys) > 0
        
    def test_center_has_rgb_features(self):
        """Test that center has RGB features."""
        rgb_keys = [k for k in Deepskin_CENTER.keys() if any(c in k for c in ['avgR', 'avgG', 'avgB', 'stdR', 'stdG', 'stdB'])]
        assert len(rgb_keys) > 0
        
    def test_center_has_hsv_features(self):
        """Test that center has HSV features."""
        hsv_keys = [k for k in Deepskin_CENTER.keys() if any(c in k for c in ['avgH', 'avgS', 'avgV', 'stdH', 'stdS', 'stdV'])]
        assert len(hsv_keys) > 0
        
    def test_center_has_redness_features(self):
        """Test that center has redness features."""
        redness_keys = [k for k in Deepskin_CENTER.keys() if 'park' in k or 'amparo' in k]
        assert len(redness_keys) > 0


class TestDeepskinScale:
    """Tests for Deepskin_SCALE constant."""
    
    def test_scale_is_dict(self):
        """Test that Deepskin_SCALE is a dictionary."""
        assert isinstance(Deepskin_SCALE, dict)
        
    def test_scale_values_are_numeric(self):
        """Test that all scale values are numeric."""
        for key, value in Deepskin_SCALE.items():
            assert isinstance(value, (int, float, np.number)), f"{key} is not numeric"
            
    def test_scale_values_positive(self):
        """Test that all scale values are positive (for valid scaling)."""
        for key, value in Deepskin_SCALE.items():
            assert value > 0, f"{key} has non-positive scale value"
            
    def test_scale_has_same_keys_as_center(self):
        """Test that scale has the same keys as center."""
        assert set(Deepskin_SCALE.keys()) == set(Deepskin_CENTER.keys())


class TestDeepskinPWATParams:
    """Tests for Deepskin_PWAT_PARAMS constant."""
    
    def test_pwat_params_is_dict(self):
        """Test that Deepskin_PWAT_PARAMS is a dictionary."""
        assert isinstance(Deepskin_PWAT_PARAMS, dict)
        
    def test_pwat_params_values_are_numeric(self):
        """Test that all PWAT param values are numeric."""
        for key, value in Deepskin_PWAT_PARAMS.items():
            assert isinstance(value, (int, float, np.number)), f"{key} is not numeric"
            
    def test_pwat_params_subset_of_center(self):
        """Test that PWAT params keys are subset of center keys."""
        for key in Deepskin_PWAT_PARAMS:
            assert key in Deepskin_CENTER, f"{key} not found in CENTER"
            
    def test_pwat_params_subset_of_scale(self):
        """Test that PWAT params keys are subset of scale keys."""
        for key in Deepskin_PWAT_PARAMS:
            assert key in Deepskin_SCALE, f"{key} not found in SCALE"


class TestDeepskinPWATBias:
    """Tests for Deepskin_PWAT_BIAS constant."""
    
    def test_pwat_bias_is_numeric(self):
        """Test that Deepskin_PWAT_BIAS is numeric."""
        assert isinstance(Deepskin_PWAT_BIAS, (int, float, np.number))
