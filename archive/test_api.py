"""
Test script for Medical RAG Assistant API
Demonstrates all endpoints and features
"""

import requests
import json
from time import sleep

# Base URL (using port 5001 to avoid macOS AirPlay conflict)
BASE_URL = "http://localhost:5001"


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def test_health_check():
    """Test health check endpoint"""
    print_section("1. Health Check")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_create_session():
    """Test session creation"""
    print_section("2. Create Session")
    response = requests.post(f"{BASE_URL}/session/create")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Response: {json.dumps(data, indent=2)}")
    return data['session_id']


def test_chat_greeting(session_id):
    """Test greeting query"""
    print_section("3. Test Greeting Query")
    response = requests.post(
        f"{BASE_URL}/chat",
        json={"query": "Hello!", "session_id": session_id}
    )
    print(f"Query: Hello!")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Intent: {data['intent']}")
    print(f"Source: {data['source']}")
    print(f"Response: {data['response'][:200]}...")


def test_chat_identity(session_id):
    """Test identity query"""
    print_section("4. Test Identity Query")
    response = requests.post(
        f"{BASE_URL}/chat",
        json={"query": "What can you do?", "session_id": session_id}
    )
    print(f"Query: What can you do?")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Intent: {data['intent']}")
    print(f"Source: {data['source']}")
    print(f"Response: {data['response'][:200]}...")


def test_chat_medical(session_id):
    """Test medical query"""
    print_section("5. Test Medical Query (DDI)")
    response = requests.post(
        f"{BASE_URL}/chat",
        json={
            "query": "What is the interaction between aspirin and warfarin?",
            "session_id": session_id,
            "include_context": True
        }
    )
    print(f"Query: What is the interaction between aspirin and warfarin?")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Intent: {data['intent']}")
    print(f"Source: {data['source']}")
    print(f"Is Safe: {data['is_safe']}")
    if 'context' in data:
        print(f"Context Retrieved: {data['context'][:150]}...")
    print(f"Response: {data['response'][:200]}...")


def test_chat_food_interaction(session_id):
    """Test food interaction query"""
    print_section("6. Test Food Interaction Query")
    response = requests.post(
        f"{BASE_URL}/chat",
        json={
            "query": "Can I take metformin with alcohol?",
            "session_id": session_id
        }
    )
    print(f"Query: Can I take metformin with alcohol?")
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Intent: {data['intent']}")
    print(f"Source: {data['source']}")
    print(f"Response: {data['response'][:200]}...")


def test_chat_multi_turn(session_id):
    """Test multi-turn conversation"""
    print_section("7. Test Multi-turn Conversation")
    
    # First query
    print("\nTurn 1:")
    response1 = requests.post(
        f"{BASE_URL}/chat",
        json={"query": "Tell me about ibuprofen", "session_id": session_id}
    )
    print(f"Query: Tell me about ibuprofen")
    print(f"Response: {response1.json()['response'][:150]}...")
    
    # Follow-up query (should use context from history)
    print("\nTurn 2:")
    response2 = requests.post(
        f"{BASE_URL}/chat",
        json={"query": "Does it interact with blood pressure medications?", "session_id": session_id}
    )
    print(f"Query: Does it interact with blood pressure medications?")
    print(f"Response: {response2.json()['response'][:150]}...")


def test_get_history(session_id):
    """Test getting session history"""
    print_section("8. Get Session History")
    response = requests.get(f"{BASE_URL}/session/history", params={"session_id": session_id})
    print(f"Status Code: {response.status_code}")
    data = response.json()
    print(f"Total Conversations: {data['count']}")
    print(f"Last 3 conversations:")
    for i, turn in enumerate(data['history'][-3:], 1):
        print(f"\n  Turn {i}:")
        print(f"    Query: {turn['query']}")
        print(f"    Response: {turn['response'][:100]}...")
        print(f"    Source: {turn['source']}")
        print(f"    Timestamp: {turn['timestamp']}")


def test_reset_session(session_id):
    """Test session reset"""
    print_section("9. Reset Session")
    response = requests.post(
        f"{BASE_URL}/session/reset",
        json={"session_id": session_id}
    )
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_error_handling():
    """Test error handling"""
    print_section("10. Test Error Handling")
    
    # Missing query field
    print("\nTest 1: Missing query field")
    response = requests.post(f"{BASE_URL}/chat", json={})
    print(f"Status Code: {response.status_code}")
    print(f"Error: {response.json()['error']}")
    
    # Empty query
    print("\nTest 2: Empty query")
    response = requests.post(f"{BASE_URL}/chat", json={"query": ""})
    print(f"Status Code: {response.status_code}")
    print(f"Error: {response.json()['error']}")
    
    # Invalid endpoint
    print("\nTest 3: Invalid endpoint")
    response = requests.get(f"{BASE_URL}/invalid")
    print(f"Status Code: {response.status_code}")
    print(f"Error: {response.json()['error']}")


def run_all_tests():
    """Run all tests"""
    print("\n" + "🏥" * 40)
    print("  Medical RAG Assistant API - Test Suite")
    print("🏥" * 40)
    
    try:
        # Test basic endpoints
        test_health_check()
        sleep(0.5)
        
        # Create session for conversation tests
        session_id = test_create_session()
        sleep(0.5)
        
        # Test different query types
        test_chat_greeting(session_id)
        sleep(0.5)
        
        test_chat_identity(session_id)
        sleep(0.5)
        
        test_chat_medical(session_id)
        sleep(0.5)
        
        test_chat_food_interaction(session_id)
        sleep(0.5)
        
        test_chat_multi_turn(session_id)
        sleep(0.5)
        
        # Test session management
        test_get_history(session_id)
        sleep(0.5)
        
        test_reset_session(session_id)
        sleep(0.5)
        
        # Test error handling
        test_error_handling()
        
        print_section("✅ All Tests Completed Successfully!")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to server!")
        print("Make sure the Flask server is running on http://localhost:5001")
        print("Run: python app.py")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")


if __name__ == "__main__":
    run_all_tests()

