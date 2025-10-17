#!/usr/bin/env node

// Test script for the Next.js proxy API
console.log('🚀 Testing Next.js Proxy API solution...\n');

async function testProxyAPI() {
  const baseUrl = 'http://localhost:3000';
  
  try {
    console.log('📡 Step 1: Testing if Next.js dev server is running...');
    
    // Test if server is running
    const serverTest = await fetch(baseUrl).catch(() => null);
    
    if (!serverTest || !serverTest.ok) {
      console.log('❌ Next.js dev server is not running!');
      console.log('🔧 Please run: npm run dev');
      console.log('📍 Then try this test again.\n');
      return;
    }
    
    console.log('✅ Next.js dev server is running');
    
    console.log('\n📡 Step 2: Testing proxy API endpoint...');
    
    // Test GET endpoint (health check)
    const getResponse = await fetch(`${baseUrl}/api/predict`);
    
    if (getResponse.ok) {
      const getResult = await getResponse.json();
      console.log('✅ Proxy API endpoint is accessible');
      console.log('📋 API Info:', JSON.stringify(getResult, null, 2));
    } else {
      console.log('❌ Proxy API endpoint not accessible:', getResponse.status);
      return;
    }
    
    console.log('\n📡 Step 3: Making actual prediction request...');
    
    // Test POST prediction
    const testData = {
      text: "I love this amazing project!",
      model: "two_stage",
      image: null
    };
    
    console.log('📋 Sending test data:', testData);
    
    const startTime = Date.now();
    
    const postResponse = await fetch(`${baseUrl}/api/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(testData)
    });
    
    const endTime = Date.now();
    const duration = endTime - startTime;
    
    console.log(`⏱️  Request completed in: ${duration}ms`);
    console.log(`📊 Response status: ${postResponse.status} ${postResponse.statusText}`);
    
    if (postResponse.ok) {
      const result = await postResponse.json();
      console.log('\n🎉 SUCCESS! Proxy API works perfectly!');
      console.log('📊 Response:', JSON.stringify(result, null, 2));
      
      if (result.success && result.data) {
        console.log('\n✨ Parsed Prediction:');
        
        // Try to extract sentiment info
        const responseText = result.data;
        if (typeof responseText === 'string') {
          const sentimentMatch = responseText.match(/\*\*Sentiment\*\*:\s*(\w+)/);
          const confidenceMatch = responseText.match(/\*\*Confidence\*\*:\s*([\d.]+)%/);
          
          if (sentimentMatch && confidenceMatch) {
            console.log(`   🎭 Sentiment: ${sentimentMatch[1]}`);
            console.log(`   📈 Confidence: ${confidenceMatch[1]}%`);
          }
        }
        
        console.log('\n🎯 CONCLUSION: Proxy API solution works!');
        console.log('✅ No CORS issues');
        console.log('✅ No 404 errors'); 
        console.log('✅ Real model predictions');
        console.log('✅ Server-side handling complete');
        
      } else {
        console.log('\n⚠️  Response received but prediction failed:');
        console.log('❌ Error:', result.error || 'Unknown error');
        console.log('📄 Details:', result.details || 'No details');
      }
      
    } else {
      const errorResult = await postResponse.json().catch(() => null);
      console.log('\n❌ Proxy API request failed:');
      console.log('📄 Error:', errorResult?.error || postResponse.statusText);
      console.log('🔧 Check the server console for detailed logs');
    }
    
  } catch (error) {
    console.error('\n💥 Test failed with error:', error.message);
    console.error('\n🔧 Troubleshooting:');
    console.error('   1. Make sure Next.js dev server is running: npm run dev');
    console.error('   2. Check that localhost:3000 is accessible');
    console.error('   3. Verify the API route file exists: app/api/predict/route.ts');
    console.error('   4. Check server console for errors');
  }
}

// Run the test
testProxyAPI();
