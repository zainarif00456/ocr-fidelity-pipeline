"""PDF processing utilities for extracting images from PDFs."""

import logging
from pathlib import Path
from typing import List, Tuple, Union, Optional
import tempfile

logger = logging.getLogger(__name__)


def pdf_to_images(pdf_path: Union[str, Path], method: str = "auto", dpi: int = 300) -> List[Path]:
    """
    Convert PDF to images (one per page).
    
    Args:
        pdf_path: Path to PDF file
        method: "pymupdf" (best, no system deps), "pdf2image" (requires poppler), 
                "pdfplumber" (fallback), or "auto"
        
    Returns:
        List of paths to extracted images (PNG format)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    logger.info(f"Converting PDF to images: {pdf_path}")
    
    # Try PyMuPDF first (best option, no system dependencies)
    if method in ["auto", "pymupdf"]:
        try:
            return _pdf_to_images_pymupdf(pdf_path, dpi=dpi)
        except (ImportError, Exception) as e:
            if method == "pymupdf":
                logger.error(f"PyMuPDF method failed: {e}")
                raise
            logger.debug(f"PyMuPDF not available: {e}, trying alternatives...")
    
    # Try pdf2image next (better quality but needs poppler)
    if method in ["auto", "pdf2image"]:
        try:
            return _pdf_to_images_pdf2image(pdf_path)
        except (ImportError, FileNotFoundError, Exception) as e:
            if method == "pdf2image":
                logger.error(f"pdf2image method failed: {e}")
                raise
            logger.debug(f"pdf2image not available: {e}, trying pdfplumber...")
    
    # Fallback to pdfplumber (no system dependencies)
    if method in ["auto", "pdfplumber"]:
        return _pdf_to_images_pdfplumber(pdf_path)
    
    raise ValueError(f"Unknown method: {method}")


def _pdf_to_images_pymupdf(pdf_path: Path, dpi: int = 300) -> List[Path]:
    """Extract images using PyMuPDF (no system dependencies needed)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF not installed. Install with: pip install pymupdf")
        raise
    
    logger.info(f"  Using PyMuPDF to extract PDF")
    
    # Save images to temporary directory
    temp_dir = Path(tempfile.gettempdir()) / f"pdf_extract_{pdf_path.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = []
    
    try:
        doc = fitz.open(str(pdf_path))
        logger.info(f"  Opened PDF with {len(doc)} pages")
        
        for page_num in range(len(doc)):
            try:
                # Render page to image at specified DPI
                scale = dpi / 72.0
                page = doc[page_num]
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                
                image_path = temp_dir / f"page_{page_num + 1:03d}.png"
                pix.save(str(image_path))
                image_paths.append(image_path)
                logger.debug(f"  Rendered page {page_num + 1}: {image_path}")
                
            except Exception as e:
                logger.warning(f"  Error rendering page {page_num + 1}: {e}")
        
        doc.close()
        
        if image_paths:
            logger.info(f"  Successfully rendered {len(image_paths)} pages")
        else:
            logger.warning(f"  No pages could be rendered")
        
        return image_paths
        
    except Exception as e:
        logger.error(f"Error with PyMuPDF: {e}")
        raise


def _pdf_to_images_pdf2image(pdf_path: Path) -> List[Path]:
    """Extract images using pdf2image (requires poppler)."""
    from pdf2image import convert_from_path
    
    try:
        # Convert PDF pages to PIL images
        images = convert_from_path(str(pdf_path), dpi=300)
        logger.info(f"  Extracted {len(images)} pages from PDF (pdf2image)")
        
        # Save images to temporary directory
        temp_dir = Path(tempfile.gettempdir()) / f"pdf_extract_{pdf_path.stem}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        image_paths = []
        for i, image in enumerate(images, 1):
            image_path = temp_dir / f"page_{i:03d}.png"
            image.save(str(image_path), "PNG")
            image_paths.append(image_path)
            logger.debug(f"  Saved: {image_path}")
        
        return image_paths
        
    except Exception as e:
        logger.error(f"Error with pdf2image: {e}")
        raise


def _pdf_to_images_pdfplumber(pdf_path: Path) -> List[Path]:
    """Extract images using pdfplumber (no system dependencies)."""
    try:
        import pdfplumber
    except ImportError:
        logger.error("pdfplumber not installed. Install with: pip install pdfplumber")
        raise
    
    temp_dir = Path(tempfile.gettempdir()) / f"pdf_extract_{pdf_path.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = []
    
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            logger.info(f"  Found {len(pdf.pages)} pages in PDF (pdfplumber)")
            
            for page_num, page in enumerate(pdf.pages, 1):
                # Extract images from page
                images = page.images
                
                if images:
                    # Save all images from this page
                    for img_num, img_obj in enumerate(images, 1):
                        try:
                            # Extract image bbox coordinates
                            im = page.within_bbox(img_obj["srcsize"]).to_image()
                            if im:
                                image_path = temp_dir / f"page_{page_num:03d}_img_{img_num:02d}.png"
                                im.save(str(image_path), "PNG")
                                image_paths.append(image_path)
                                logger.debug(f"  Saved: {image_path}")
                        except Exception as e:
                            logger.debug(f"  Could not extract image: {e}")
                
                # If no images found, try rendering page as image
                if not images or len(images) == 0:
                    try:
                        import fitz  # Part of PyMuPDF
                        doc = fitz.open(str(pdf_path))
                        pix = doc[page_num - 1].get_pixmap(matrix=fitz.Matrix(4.17, 4.17))
                        image_path = temp_dir / f"page_{page_num:03d}.png"
                        pix.save(str(image_path))
                        image_paths.append(image_path)
                        logger.debug(f"  Rendered page as image: {image_path}")
                    except ImportError:
                        logger.debug(f"PyMuPDF not available for page {page_num}")
        
        if not image_paths:
            logger.warning("No images extracted from PDF. Try installing pdf2image + poppler.")
        
        return image_paths
        
    except Exception as e:
        logger.error(f"Error with pdfplumber: {e}")
        raise


def pdf_to_text_pdfplumber(pdf_path: Union[str, Path]) -> str:
    """
    Extract text directly from PDF using pdfplumber (no OCR).
    
    Note: This extracts existing text from PDFs. For handwritten text,
    use pdf_to_images() with the OCR pipeline instead.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Extracted text from all pages
    """
    try:
        import pdfplumber
    except ImportError:
        logger.error("pdfplumber not installed. Install with: pip install pdfplumber")
        raise
    
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    logger.info(f"Extracting text from PDF: {pdf_path}")
    
    all_text = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            logger.info(f"  PDF has {len(pdf.pages)} pages")
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                all_text.append(f"--- Page {i} ---\n{text}")
                logger.debug(f"  Extracted page {i}")
        
        return "\n\n".join(all_text)
        
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise
