#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for deepskin/__main__.py module (CLI interface).
"""
import sys
import importlib
from unittest.mock import patch, MagicMock

# Mock heavy dependencies before any other imports
sys.modules['mahotas'] = MagicMock()
sys.modules['mahotas.features'] = MagicMock()
sys.modules['tensorflow'] = MagicMock()
sys.modules['tensorflow.keras'] = MagicMock()
sys.modules['tensorflow.keras.layers'] = MagicMock()
sys.modules['tensorflow.keras.models'] = MagicMock()
sys.modules['tensorflow.keras.applications'] = MagicMock()
sys.modules['gdown'] = MagicMock()

# Setup Mahotas mock to return proper values
mahotas_mock = MagicMock()
mahotas_mock.features.haralick.return_value = MagicMock(ravel=MagicMock(return_value=[0.0]*13))
sys.modules['mahotas'].features = mahotas_mock.features

# Now setup segmentation patch before importing main module
with patch('deepskin.segmentation.wound_segmentation') as mock_seg:
    with patch('deepskin.pwat.evaluate_PWAT_score') as mock_pwat:
        mock_seg.return_value = MagicMock()
        mock_pwat.return_value = 15.5
        
        import pytest
        import numpy as np
        import cv2

        class TestMainCLI:
            """Tests for the CLI interface."""

            @pytest.fixture
            def mock_image(self):
                """Create a mock BGR image (as returned by cv2.imread)."""
                return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

            @pytest.fixture
            def mock_mask(self):
                """Create a mock segmentation mask."""
                mask = np.zeros((100, 100, 3), dtype=np.uint8)
                mask[:, :, 2] = 255  # background
                mask[10:90, 10:90, 1] = 255  # body
                mask[10:90, 10:90, 2] = 0
                mask[30:70, 30:70, 0] = 255  # wound
                mask[30:70, 30:70, 1] = 0
                return mask

            def test_parse_args_version(self):
                """Test version flag parsing."""
                test_args = ['deepskin', '--version']
                with patch.object(sys, 'argv', test_args):
                    from deepskin.__main__ import parse_args
                    args = parse_args()
                    assert args.version is True

            def test_parse_args_input(self):
                """Test input file argument parsing."""
                test_args = ['deepskin', '--input', 'test_image.png']
                with patch.object(sys, 'argv', test_args):
                    from deepskin.__main__ import parse_args
                    args = parse_args()
                    assert args.filepath == 'test_image.png'

            def test_parse_args_mask(self):
                """Test mask flag parsing."""
                test_args = ['deepskin', '--input', 'test.png', '--mask']
                with patch.object(sys, 'argv', test_args):
                    from deepskin.__main__ import parse_args
                    args = parse_args()
                    assert args.mask is True

            def test_parse_args_pwat(self):
                """Test pwat flag parsing."""
                test_args = ['deepskin', '--input', 'test.png', '--pwat']
                with patch.object(sys, 'argv', test_args):
                    from deepskin.__main__ import parse_args
                    args = parse_args()
                    assert args.pwat is True

            def test_parse_args_verbose(self):
                """Test verbose flag parsing."""
                test_args = ['deepskin', '--input', 'test.png', '--verbose']
                with patch.object(sys, 'argv', test_args):
                    from deepskin.__main__ import parse_args
                    args = parse_args()
                    assert args.verbose is True

            def test_main_version(self, capsys):
                """Test version output."""
                test_args = ['deepskin', '--version']
                with patch.object(sys, 'argv', test_args):
                    with pytest.raises(SystemExit) as excinfo:
                        from deepskin.__main__ import main
                        main()
                    
                    # Version command should exit successfully
                    assert excinfo.value.code == 0
                    
                captured = capsys.readouterr()
                assert 'Deepskin package v' in captured.out

            def test_main_no_input(self, capsys):
                """Test error when no input is provided."""
                test_args = ['deepskin']
                with patch.object(sys, 'argv', test_args):
                    with pytest.raises(SystemExit) as excinfo:
                        from deepskin.__main__ import main
                        main()
                    
                    # Should exit with error
                    assert excinfo.value.code == 1
                    
                captured = capsys.readouterr()
                assert 'Error' in captured.out or 'required' in captured.out.lower()

            def test_main_file_not_found(self, capsys):
                """Test error when input file doesn't exist."""
                test_args = ['deepskin', '--input', 'nonexistent.png']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=False):
                        with pytest.raises(SystemExit) as excinfo:
                            from deepskin.__main__ import main
                            main()
                        
                        assert excinfo.value.code == 1
                    
                captured = capsys.readouterr()
                assert 'not found' in captured.out.lower()

            def test_main_mask_mode(self, mock_image, mock_mask):
                """Test mask mode execution."""
                test_args = ['deepskin', '--input', 'test.png', '--mask']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True) as mock_write:
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask):
                                    # Force reimport
                                    if 'deepskin.__main__' in sys.modules:
                                        del sys.modules['deepskin.__main__']
                                    from deepskin.__main__ import main
                                    main()
                                    
                                    # Should write the mask file
                                    mock_write.assert_called_once()

            def test_main_pwat_mode(self, mock_image, mock_mask):
                """Test PWAT mode execution."""
                test_args = ['deepskin', '--input', 'test.png', '--pwat']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True):
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask):
                                    with patch('deepskin.pwat.evaluate_PWAT_score', return_value=15.5) as mock_pwat_func:
                                        # Force reimport
                                        if 'deepskin.__main__' in sys.modules:
                                            del sys.modules['deepskin.__main__']
                                        from deepskin.__main__ import main
                                        main()
                                        
                                        # Should call PWAT evaluation
                                        mock_pwat_func.assert_called_once()

            def test_main_both_mask_and_pwat(self, mock_image, mock_mask):
                """Test both mask and PWAT mode."""
                test_args = ['deepskin', '--input', 'test.png', '--mask', '--pwat']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True) as mock_write:
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask) as mock_segment:
                                    with patch('deepskin.pwat.evaluate_PWAT_score', return_value=15.5) as mock_pwat_func:
                                        # Force reimport
                                        if 'deepskin.__main__' in sys.modules:
                                            del sys.modules['deepskin.__main__']
                                        from deepskin.__main__ import main
                                        main()
                                        
                                        # Should call segmentation and PWAT once each
                                        mock_segment.assert_called_once()
                                        mock_pwat_func.assert_called_once()
                                        # Should write the mask file
                                        mock_write.assert_called_once()

            def test_main_image_load_flow(self, mock_image):
                """Test that image is loaded and converted correctly."""
                test_args = ['deepskin', '--input', 'test.png', '--mask']
                mock_segment_func = MagicMock(return_value=np.zeros((100, 100, 3), dtype=np.uint8))
                
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image) as mock_read:
                            with patch('cv2.imwrite', return_value=True):
                                with patch('deepskin.segmentation.wound_segmentation', mock_segment_func):
                                    # Force reimport
                                    if 'deepskin.__main__' in sys.modules:
                                        del sys.modules['deepskin.__main__']
                                    from deepskin.__main__ import main
                                    main()
                                    
                                    # Image should be read
                                    mock_read.assert_called_once()
                                    # Segmentation should be called
                                    mock_segment_func.assert_called_once()

            def test_main_output_filename(self, mock_image, mock_mask):
                """Test that output filename is correctly generated."""
                test_args = ['deepskin', '--input', '/path/to/test_image.png', '--mask']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True) as mock_write:
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask):
                                    # Force reimport
                                    if 'deepskin.__main__' in sys.modules:
                                        del sys.modules['deepskin.__main__']
                                    from deepskin.__main__ import main
                                    main()
                                    
                                    # Check output filename
                                    mock_write.assert_called_once()
                                    outfile_path = mock_write.call_args[0][0]
                                    assert 'test_image_deepskin_mask.png' in outfile_path

            def test_main_pwat_output(self, mock_image, mock_mask, capsys):
                """Test that PWAT score is printed correctly."""
                test_args = ['deepskin', '--input', 'test.png', '--pwat']
                expected_pwat = 15.5
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True):
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask):
                                    with patch('deepskin.pwat.evaluate_PWAT_score', return_value=expected_pwat):
                                        # Force reimport
                                        if 'deepskin.__main__' in sys.modules:
                                            del sys.modules['deepskin.__main__']
                                        from deepskin.__main__ import main
                                        main()
                                        
                captured = capsys.readouterr()
                assert f'{expected_pwat:.3f}' in captured.out

            def test_main_verbose_output(self, mock_image, mock_mask, capsys):
                """Test verbose mode output."""
                test_args = ['deepskin', '--input', 'test.png', '--mask', '--verbose']
                with patch.object(sys, 'argv', test_args):
                    with patch('os.path.exists', return_value=True):
                        with patch('cv2.imread', return_value=mock_image):
                            with patch('cv2.imwrite', return_value=True):
                                with patch('deepskin.segmentation.wound_segmentation', return_value=mock_mask):
                                    # Force reimport
                                    if 'deepskin.__main__' in sys.modules:
                                        del sys.modules['deepskin.__main__']
                                    from deepskin.__main__ import main
                                    main()
                                        
                captured = capsys.readouterr()
                # Should have banner output and progress messages when verbose=True
                assert len(captured.out) > 0
