#!/usr/bin/env node

// Comprehensive endpoint testing script for Hugging Face Gradio Space
const fetch = (...args) => import('node-fetch').then(({default: fetch}) => fetch(...args));

const SPACE_URL = 'https://nasark-multimodal-sentiment-demo.hf.space';

// Test data matching your Space's expected format
const testData = {
  data: [
    "I love this amazing project!", // text input
    null,                          // image input (null for text-only test)
    "two_stage"                   // model selection
  ]
};

// All possible endpoint formats to test
const endpoints = [
  // Standard Gradio formats
  '/call/predict',
  '/api/predict',
  '/predict',
  '/run/predict',
  
  // Alternative formats
  '/api/call/predict',
  '/gradio/predict',
  '/v1/predict',
  '/inference',
  '/infer',
  
  // Queue-based formats
  '/queue/predict',
  '/queue/join',
  '/call/predict/queue',
  
  // Direct function call formats
  '/fn/predict',
  '/function/predict'
];

console.log('🚀 Starting comprehensive endpoint testing...');
console.log(`📍 Base URL: ${SPACE_URL}`);
console.log(`📋 Test data:`, JSON.stringify(testData, null, 2));
console.log(`🎯 Testing ${endpoints.length} different endpoint formats...\n`);

// Test each endpoint
async function testEndpoint(endpoint) {
  const fullUrl = `${SPACE_URL}${endpoint}`;
  
  console.log(`\n🔍 Testing: ${fullUrl}`);
  
  try {
    const response = await fetch(fullUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
        'User-Agent': 'EndpointTest/1.0'
      },
      body: JSON.stringify(testData)
    });

    console.log(`   📊 Status: ${response.status} ${response.statusText}`);
    
    if (response.ok) {
      const result = await response.json();
      console.log(`   ✅ SUCCESS! Response:`, JSON.stringify(result, null, 2));
      
      // Check if it's an async response with event_id
      if (result.event_id) {
        console.log(`   🔄 Got event_id: ${result.event_id}, testing polling...`);
        await testPolling(fullUrl, result.event_id);
      }
      
      return { success: true, endpoint, fullUrl, response: result };
    } else {
      console.log(`   ❌ Failed: ${response.status}`);
      
      // Try to get error details
      try {
        const errorText = await response.text();
        if (errorText) {
          console.log(`   📄 Error details: ${errorText.substring(0, 200)}...`);
        }
      } catch (e) {
        console.log(`   📄 Could not read error details`);
      }
      
      return { success: false, endpoint, fullUrl, status: response.status };
    }
    
  } catch (error) {
    console.log(`   ❌ Network error: ${error.message}`);
    return { success: false, endpoint, fullUrl, error: error.message };
  }
}

// Test polling for async responses
async function testPolling(baseUrl, eventId) {
  const pollUrl = `${baseUrl}/${eventId}`;
  console.log(`   ⏳ Polling: ${pollUrl}`);
  
  try {
    const pollResponse = await fetch(pollUrl, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
        'User-Agent': 'EndpointTest/1.0'
      }
    });
    
    if (pollResponse.ok) {
      const pollResult = await pollResponse.json();
      console.log(`   📊 Poll result:`, JSON.stringify(pollResult, null, 2));
      return true;
    } else {
      console.log(`   ⚠️ Polling failed: ${pollResponse.status}`);
      return false;
    }
  } catch (error) {
    console.log(`   ⚠️ Polling error: ${error.message}`);
    return false;
  }
}

// Test connection to base URL
async function testConnection() {
  console.log(`\n🌐 Testing base connection to: ${SPACE_URL}`);
  
  try {
    const response = await fetch(SPACE_URL, {
      method: 'GET',
      headers: {
        'User-Agent': 'EndpointTest/1.0'
      }
    });
    
    console.log(`   📊 Base connection: ${response.status} ${response.statusText}`);
    
    if (response.ok) {
      console.log(`   ✅ Base URL is accessible`);
    } else {
      console.log(`   ⚠️ Base URL returned: ${response.status}`);
    }
  } catch (error) {
    console.log(`   ❌ Base connection failed: ${error.message}`);
  }
}

// Test /info endpoint
async function testInfoEndpoint() {
  console.log(`\n📋 Testing API info endpoint: ${SPACE_URL}/info`);
  
  try {
    const response = await fetch(`${SPACE_URL}/info`, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
        'User-Agent': 'EndpointTest/1.0'
      }
    });
    
    if (response.ok) {
      const info = await response.json();
      console.log(`   ✅ Info endpoint works! Available endpoints:`);
      console.log(JSON.stringify(info, null, 2));
      return info;
    } else {
      console.log(`   ❌ Info endpoint failed: ${response.status}`);
    }
  } catch (error) {
    console.log(`   ❌ Info endpoint error: ${error.message}`);
  }
  
  return null;
}

// Main test function
async function runTests() {
  console.log('=' .repeat(80));
  console.log('🧪 HUGGING FACE SPACE ENDPOINT TESTING');
  console.log('=' .repeat(80));
  
  // Test basic connection
  await testConnection();
  
  // Test info endpoint
  const apiInfo = await testInfoEndpoint();
  
  console.log('\n' + '-'.repeat(80));
  console.log('🎯 TESTING ALL ENDPOINT FORMATS');
  console.log('-'.repeat(80));
  
  const results = [];
  
  // Test all endpoints
  for (const endpoint of endpoints) {
    const result = await testEndpoint(endpoint);
    results.push(result);
    
    // Add a small delay between requests
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  
  // Summary
  console.log('\n' + '='.repeat(80));
  console.log('📊 SUMMARY OF RESULTS');
  console.log('='.repeat(80));
  
  const successfulEndpoints = results.filter(r => r.success);
  const failedEndpoints = results.filter(r => !r.success);
  
  console.log(`\n✅ SUCCESSFUL ENDPOINTS (${successfulEndpoints.length}):`);
  if (successfulEndpoints.length > 0) {
    successfulEndpoints.forEach(result => {
      console.log(`   🎉 ${result.fullUrl}`);
    });
  } else {
    console.log(`   😞 No endpoints worked successfully`);
  }
  
  console.log(`\n❌ FAILED ENDPOINTS (${failedEndpoints.length}):`);
  failedEndpoints.forEach(result => {
    console.log(`   💔 ${result.endpoint} - ${result.status || result.error}`);
  });
  
  // Recommendations
  console.log('\n' + '='.repeat(80));
  console.log('💡 RECOMMENDATIONS');
  console.log('='.repeat(80));
  
  if (successfulEndpoints.length > 0) {
    console.log(`\n🎯 Use this endpoint in your frontend:`);
    console.log(`   const API_ENDPOINT = "${successfulEndpoints[0].endpoint}"`);
    console.log(`   const FULL_URL = "${successfulEndpoints[0].fullUrl}"`);
  } else {
    console.log(`\n🔧 Troubleshooting suggestions:`);
    console.log(`   1. Check if the Space is running: ${SPACE_URL}`);
    console.log(`   2. Verify the Space is public (not private)`);
    console.log(`   3. Check if the Space requires authentication`);
    console.log(`   4. Try using the Gradio Client library instead`);
    console.log(`   5. Consider CORS issues with localhost`);
  }
  
  console.log('\n🏁 Testing completed!');
}

// Run the tests
runTests().catch(error => {
  console.error('💥 Test script failed:', error);
  process.exit(1);
});
