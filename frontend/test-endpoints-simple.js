#!/usr/bin/env node

// Simple endpoint testing script using built-in Node.js modules
const https = require('https');
const http = require('http');
const { URL } = require('url');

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
  '/call/predict',     // Correct Gradio format
  '/api/predict',      // Alternative format
  '/predict',          // Direct format
  '/run/predict',      // Alternative format
  '/api/call/predict', // Nested format
  '/gradio/predict',   // Gradio specific
];

console.log('🚀 Starting endpoint testing...');
console.log(`📍 Base URL: ${SPACE_URL}`);
console.log(`📋 Test data:`, JSON.stringify(testData, null, 2));
console.log(`🎯 Testing ${endpoints.length} endpoint formats...\n`);

// Make HTTP request using Node.js built-in modules
function makeRequest(url, method = 'GET', postData = null) {
  return new Promise((resolve, reject) => {
    const parsedUrl = new URL(url);
    const isHttps = parsedUrl.protocol === 'https:';
    const client = isHttps ? https : http;
    
    const options = {
      hostname: parsedUrl.hostname,
      port: parsedUrl.port || (isHttps ? 443 : 80),
      path: parsedUrl.pathname,
      method: method,
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/json',
        'User-Agent': 'EndpointTest/1.0'
      }
    };
    
    if (postData) {
      const data = JSON.stringify(postData);
      options.headers['Content-Length'] = Buffer.byteLength(data);
    }
    
    const req = client.request(options, (res) => {
      let responseData = '';
      
      res.on('data', (chunk) => {
        responseData += chunk;
      });
      
      res.on('end', () => {
        try {
          const jsonData = responseData ? JSON.parse(responseData) : null;
          resolve({
            status: res.statusCode,
            statusText: res.statusMessage,
            data: jsonData,
            rawData: responseData
          });
        } catch (e) {
          resolve({
            status: res.statusCode,
            statusText: res.statusMessage,
            data: null,
            rawData: responseData
          });
        }
      });
    });
    
    req.on('error', (error) => {
      reject(error);
    });
    
    if (postData) {
      req.write(JSON.stringify(postData));
    }
    
    req.end();
  });
}

// Test each endpoint
async function testEndpoint(endpoint) {
  const fullUrl = `${SPACE_URL}${endpoint}`;
  
  console.log(`\n🔍 Testing: ${fullUrl}`);
  
  try {
    const response = await makeRequest(fullUrl, 'POST', testData);
    
    console.log(`   📊 Status: ${response.status} ${response.statusText}`);
    
    if (response.status >= 200 && response.status < 300) {
      console.log(`   ✅ SUCCESS! Response:`, JSON.stringify(response.data, null, 2));
      
      // Check if it's an async response with event_id
      if (response.data && response.data.event_id) {
        console.log(`   🔄 Got event_id: ${response.data.event_id}, testing polling...`);
        await testPolling(fullUrl, response.data.event_id);
      }
      
      return { success: true, endpoint, fullUrl, response: response.data };
    } else {
      console.log(`   ❌ Failed: ${response.status}`);
      if (response.rawData) {
        console.log(`   📄 Error details: ${response.rawData.substring(0, 200)}...`);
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
    const pollResponse = await makeRequest(pollUrl, 'GET');
    
    if (pollResponse.status >= 200 && pollResponse.status < 300) {
      console.log(`   📊 Poll result:`, JSON.stringify(pollResponse.data, null, 2));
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
    const response = await makeRequest(SPACE_URL, 'GET');
    
    console.log(`   📊 Base connection: ${response.status} ${response.statusText}`);
    
    if (response.status >= 200 && response.status < 400) {
      console.log(`   ✅ Base URL is accessible`);
      return true;
    } else {
      console.log(`   ⚠️ Base URL returned: ${response.status}`);
      return false;
    }
  } catch (error) {
    console.log(`   ❌ Base connection failed: ${error.message}`);
    return false;
  }
}

// Test /info endpoint
async function testInfoEndpoint() {
  console.log(`\n📋 Testing API info endpoint: ${SPACE_URL}/info`);
  
  try {
    const response = await makeRequest(`${SPACE_URL}/info`, 'GET');
    
    if (response.status >= 200 && response.status < 300 && response.data) {
      console.log(`   ✅ Info endpoint works! Available endpoints:`);
      console.log(JSON.stringify(response.data, null, 2));
      return response.data;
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
  const connected = await testConnection();
  
  if (!connected) {
    console.log('\n❌ Cannot connect to base URL. Aborting tests.');
    return;
  }
  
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
    await new Promise(resolve => setTimeout(resolve, 1000));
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
    
    console.log(`\n💡 RECOMMENDED ENDPOINT FOR YOUR FRONTEND:`);
    console.log(`   const API_ENDPOINT = "${successfulEndpoints[0].endpoint}"`);
    console.log(`   const FULL_URL = "${successfulEndpoints[0].fullUrl}"`);
  } else {
    console.log(`   😞 No endpoints worked successfully`);
  }
  
  console.log(`\n❌ FAILED ENDPOINTS (${failedEndpoints.length}):`);
  failedEndpoints.forEach(result => {
    console.log(`   💔 ${result.endpoint} - ${result.status || result.error}`);
  });
  
  console.log('\n🏁 Testing completed!');
  
  return successfulEndpoints;
}

// Run the tests
runTests().catch(error => {
  console.error('💥 Test script failed:', error);
  process.exit(1);
});
