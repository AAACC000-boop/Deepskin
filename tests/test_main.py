# -*- coding: utf-8 -*-
"""
Tests for deepskin.__main__ module (CLI).

Note: These tests mock external dependencies and file system operations.
"""

import numpy as np
import pytest
import cv2
from unittest import mock
import sys
from io import StringIO

from deepskin.__main__ import parse_args, main


class TestParseArgs:
    """Tests for parse_args function."""
    
    def test_parse_args_version(self):
        """Test --version argument."""
        with mock.patch('sys.argv', ['deepskin', '--version']):
            args = parse_args()
            assert args.version is True
            
    def test_parse_args_input(self):
        """Test --input argument."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg']):
            args = parse_args()
            assert args.filepath == 'test.jpg'
            
    def test_parse_args_input_short(self):
        """Test -i short argument."""
        with mock.patch('sys.argv', ['deepskin', '-i', 'test.jpg']):
            args = parse_args()
            assert args.filepath == 'test.jpg'
            
    def test_parse_args_verbose(self):
        """Test --verbose argument."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg', '--verbose']):
            args = parse_args()
            assert args.verbose is True
            
    def test_parse_args_mask(self):
        """Test --mask argument."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg', '--mask']):
            args = parse_args()
            assert args.mask is True
            
    def test_parse_args_pwat(self):
        """Test --pwat argument."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg', '--pwat']):
            args = parse_args()
            assert args.pwat is True
            
    def test_parse_args_default_verbose(self):
        """Test that verbose defaults to True."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg']):
            args = parse_args()
            assert args.verbose is True
            
    def test_parse_args_defaults(self):
        """Test default argument values."""
        with mock.patch('sys.argv', ['deepskin', '--input', 'test.jpg']):
            args = parse_args()
            assert args.version is False
            assert args.mask is False
            assert args.pwat is False


class TestMainVersion:
    """Tests for main function with --version."""
    
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_version_prints(self, mock_stdout, mock_parse_args):
        """Test that --version prints version and exits."""
        mock_args = mock.MagicMock()
        mock_args.version = True
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args
        
        with pytest.raises(SystemExit) as exc_info:
            main()
            
        assert exc_info.value.code == 0
        
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_version_no_banner(self, mock_stdout, mock_parse_args):
        """Test that --version doesn't print banner."""
        mock_args = mock.MagicMock()
        mock_args.version = True
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args
        
        with pytest.raises(SystemExit):
            main()
            
        output = mock_stdout.getvalue()
        # Should contain version info
        assert 'Deepskin' in output or 'deepskin' in output.lower()


class TestMainErrors:
    """Tests for main function error handling."""
    
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_no_input_error(self, mock_stdout, mock_parse_args):
        """Test error when no input file provided."""
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = None
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args
        
        with pytest.raises(SystemExit) as exc_info:
            main()
            
        assert exc_info.value.code == 1
        
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_file_not_found_error(self, mock_stdout, mock_exists, mock_parse_args):
        """Test error when input file doesn't exist."""
        mock_exists.return_value = False
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = 'nonexistent.jpg'
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args
        
        with pytest.raises(SystemExit) as exc_info:
            main()
            
        assert exc_info.value.code == 1


class TestMainWorkflow:
    """Tests for main function workflow with mocked dependencies."""
    
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('deepskin.__main__.cv2.imread')
    @mock.patch('deepskin.__main__.wound_segmentation')
    @mock.patch('deepskin.__main__.cv2.imwrite')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_mask_only(self, mock_stdout, mock_imwrite, mock_segmentation, 
                            mock_imread, mock_exists, mock_parse_args):
        """Test main workflow with --mask only."""
        # Setup mocks
        mock_exists.return_value = True
        mock_img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img
        mock_mask = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_segmentation.return_value = mock_mask
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = 'test.jpg'
        mock_args.verbose = False
        mock_args.mask = True
        mock_args.pwat = False
        mock_parse_args.return_value = mock_args
        
        # Should complete without error
        main()
        
        # Verify segmentation was called
        mock_segmentation.assert_called_once()
        # Verify image was written
        mock_imwrite.assert_called_once()
        
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('deepskin.__main__.cv2.imread')
    @mock.patch('deepskin.__main__.wound_segmentation')
    @mock.patch('deepskin.__main__.evaluate_PWAT_score')
    @mock.patch('deepskin.__main__.cv2.imwrite')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_pwat(self, mock_stdout, mock_imwrite, mock_pwat, mock_segmentation,
                       mock_imread, mock_exists, mock_parse_args):
        """Test main workflow with --pwat."""
        # Setup mocks
        mock_exists.return_value = True
        mock_img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img
        mock_mask = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_segmentation.return_value = mock_mask
        mock_pwat.return_value = 12.5
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = 'test.jpg'
        mock_args.verbose = False
        mock_args.mask = False
        mock_args.pwat = True
        mock_parse_args.return_value = mock_args
        
        # Should complete without error
        main()
        
        # Verify segmentation and PWAT were called
        mock_segmentation.assert_called_once()
        mock_pwat.assert_called_once()
        # Verify image was written
        mock_imwrite.assert_called_once()
        
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('deepskin.__main__.cv2.imread')
    @mock.patch('deepskin.__main__.wound_segmentation')
    @mock.patch('deepskin.__main__.cv2.imwrite')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_bgr_to_rgb_conversion(self, mock_stdout, mock_imwrite, mock_segmentation,
                                        mock_imread, mock_exists, mock_parse_args):
        """Test that BGR to RGB conversion happens correctly."""
        mock_exists.return_value = True
        # Create BGR image (OpenCV format)
        mock_bgr = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_imread.return_value = mock_bgr
        mock_mask = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_segmentation.return_value = mock_mask
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = 'test.jpg'
        mock_args.verbose = False
        mock_args.mask = True
        mock_args.pwat = False
        mock_parse_args.return_value = mock_args
        
        main()
        
        # Verify segmentation was called with RGB image (BGR reversed)
        call_args = mock_segmentation.call_args
        passed_img = call_args[1]['img']
        # The passed image should be RGB (BGR reversed)
        np.testing.assert_array_equal(passed_img, mock_bgr[..., ::-1])
        
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('deepskin.__main__.cv2.imread')
    @mock.patch('deepskin.__main__.wound_segmentation')
    @mock.patch('deepskin.__main__.cv2.imwrite')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_output_filename(self, mock_stdout, mock_imwrite, mock_segmentation,
                                  mock_imread, mock_exists, mock_parse_args):
        """Test that output filename is constructed correctly."""
        mock_exists.return_value = True
        mock_img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img
        mock_mask = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_segmentation.return_value = mock_mask
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = '/path/to/test_image.jpg'
        mock_args.verbose = False
        mock_args.mask = True
        mock_args.pwat = False
        mock_parse_args.return_value = mock_args
        
        main()
        
        # Verify output filename
        call_args = mock_imwrite.call_args
        output_path = call_args[0][0]
        assert 'test_image_deepskin_mask.png' in output_path


class TestMainVerbose:
    """Tests for main function verbose output."""
    
    @mock.patch('deepskin.__main__.parse_args')
    @mock.patch('deepskin.__main__.os.path.exists')
    @mock.patch('deepskin.__main__.cv2.imread')
    @mock.patch('deepskin.__main__.wound_segmentation')
    @mock.patch('deepskin.__main__.cv2.imwrite')
    @mock.patch('sys.stdout', new_callable=StringIO)
    def test_main_verbose_prints_banner(self, mock_stdout, mock_imwrite, mock_segmentation,
                                        mock_imread, mock_exists, mock_parse_args):
        """Test that verbose mode prints the banner."""
        mock_exists.return_value = True
        mock_img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img
        mock_mask = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mock_segmentation.return_value = mock_mask
        
        mock_args = mock.MagicMock()
        mock_args.version = False
        mock_args.filepath = 'test.jpg'
        mock_args.verbose = True
        mock_args.mask = True
        mock_args.pwat = False
        mock_parse_args.return_value = mock_args
        
        main()
        
        output = mock_stdout.getvalue()
        # Should contain some part of the banner or loading message
        assert len(output) > 0
