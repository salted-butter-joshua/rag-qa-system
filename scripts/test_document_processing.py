#!/usr/bin/env python3
"""Test script for document processing strategies."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.document_service import document_service
from src.core.document_processor import DocumentProcessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def test_document_processing():
    """Test various document processing strategies."""
    print("🧪 Testing Document Processing Strategies")
    print("=" * 50)

    # Start monitoring
    await document_service.start_monitoring()

    try:
        # Test different domains
        test_cases = [
            {
                "name": "General Text Document",
                "domain": "general",
                "content": """# Introduction

This is a general document with multiple sections.

## Section 1

Some content here with paragraphs.

## Section 2

More content with different topics.""",
                "filename": "test_general.md"
            },
            {
                "name": "Technical Documentation",
                "domain": "technical",
                "content": """# API Documentation

## Authentication

Use OAuth 2.0 for authentication.

```python
# Example code
def authenticate():
    return "token"
```

## Endpoints

- GET /users
- POST /users""",
                "filename": "api_docs.md"
            },
            {
                "name": "Legal Document",
                "domain": "legal",
                "content": """LEGAL AGREEMENT

SECTION 1: PARTIES

This agreement is between Party A and Party B.

Article 1.1: Definitions

"Confidential Information" means...

§ 2.1 Obligations

Each party shall maintain confidentiality.""",
                "filename": "contract.txt"
            }
        ]

        for test_case in test_cases:
            print(f"\n📄 Testing: {test_case['name']}")
            print(f"   Domain: {test_case['domain']}")
            print(f"   File: {test_case['filename']}")

            try:
                # Create temporary file
                temp_file = Path(f"/tmp/{test_case['filename']}")
                temp_file.parent.mkdir(exist_ok=True)
                temp_file.write_text(test_case['content'])

                # Process document
                result = await document_service.process_document_async(
                    file_path=str(temp_file),
                    domain=test_case['domain']
                )

                print("   ✅ Success!"                print(f"   📊 Chunks: {result['chunks']}")
                print(f"   🏷️  Domain: {result['domain']}")
                print(f"   📋 Documents: {len(result['document_ids'])}")

                # Clean up
                temp_file.unlink(missing_ok=True)

            except Exception as e:
                print(f"   ❌ Failed: {e}")

        # Show metrics
        print("
📈 Processing Metrics:"        metrics = document_service.get_metrics()
        print(f"   Total processed: {metrics['total_processed']}")
        print(".2%")
        print(".2f")
        print(f"   Total chunks: {metrics['total_chunks_created']}")

        if metrics['domain_distribution']:
            print("   Domain distribution:"            for domain, count in metrics['domain_distribution'].items():
                print(f"     {domain}: {count}")

        # Show system resources
        resources = document_service.get_system_resources()
        if resources:
            print("
💻 System Resources:"            print(".1f")
            print(".1f")
            print(".1f")
            print(f"   Active threads: {resources.active_threads}")

    finally:
        await document_service.cleanup()


async def test_supported_extensions():
    """Test supported file extensions."""
    print("\n🔍 Supported File Extensions:")
    print("=" * 30)

    from src.core.document_config import SUPPORTED_EXTENSIONS, ALL_SUPPORTED_EXTENSIONS

    for category, extensions in SUPPORTED_EXTENSIONS.items():
        print(f"📁 {category.capitalize()}: {sorted(extensions)}")

    print(f"\n🎯 Total supported: {len(ALL_SUPPORTED_EXTENSIONS)} extensions")
    print(f"   All: {sorted(ALL_SUPPORTED_EXTENSIONS)}")


def test_domain_detection():
    """Test domain detection logic."""
    print("\n🎯 Domain Detection Test:")
    print("=" * 25)

    test_files = [
        ("contract_agreement.pdf", "legal"),
        ("api_documentation.md", "technical"),
        ("financial_report.docx", "financial"),
        ("user_manual.pdf", "technical"),
        ("random_document.txt", "general"),
        ("script.py", "technical"),
    ]

    for filename, expected in test_files:
        detected = document_service._detect_domain(filename)
        status = "✅" if detected == expected else "❌"
        print(f"   {status} {filename} -> {detected} (expected: {expected})")


if __name__ == "__main__":
    print("🚀 Document Processing Strategy Test Suite")
    print("=" * 50)

    # Run tests
    asyncio.run(test_supported_extensions())
    test_domain_detection()
    asyncio.run(test_document_processing())

    print("\n✨ Test suite completed!")