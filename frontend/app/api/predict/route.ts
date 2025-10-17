import { NextRequest, NextResponse } from 'next/server'

const HF_SPACE_URL = 'https://nasark-multimodal-sentiment-demo.hf.space'

export async function POST(request: NextRequest) {
  try {
    console.log('🚀 Proxy API: Received prediction request')
    
    // Parse the incoming request
    const body = await request.json()
    const { text, image, model } = body
    
    console.log('📋 Request data:', { text, model, hasImage: !!image })
    
    // Prepare data for HF Space
    const requestData = {
      data: [
        text || "",     // text input
        image || null,  // image input (data URL or null)
        model          // model selection
      ]
    }
    
    console.log('🎯 Calling HF Space directly from server...')
    
    // Try multiple endpoints in order of likely success
    const endpoints = [
      '/call/predict',
      '/api/predict', 
      '/predict'
    ]
    
    let response = null
    let successfulEndpoint = ''
    
    for (const endpoint of endpoints) {
      const fullUrl = `${HF_SPACE_URL}${endpoint}`
      console.log(`🔍 Trying: ${fullUrl}`)
      
      try {
        response = await fetch(fullUrl, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'User-Agent': 'NextJS-Proxy/1.0'
          },
          body: JSON.stringify(requestData)
        })
        
        console.log(`📊 Response: ${response.status} ${response.statusText}`)
        
        if (response.ok) {
          successfulEndpoint = fullUrl
          console.log(`✅ Success with: ${fullUrl}`)
          break
        } else {
          const errorText = await response.text()
          console.log(`❌ Failed: ${response.status} - ${errorText}`)
          
          // Check for queue-based response
          if (errorText.includes('event_id') || errorText.includes('queue')) {
            console.log('🔄 Detected queue-based response, handling...')
            try {
              const queueResponse = JSON.parse(errorText)
              if (queueResponse.event_id) {
                // Handle async queue response
                const result = await handleQueueResponse(fullUrl, queueResponse.event_id)
                if (result) {
                  return NextResponse.json({
                    success: true,
                    data: result,
                    endpoint: fullUrl,
                    processingTime: 0 // Will be calculated by client
                  })
                }
              }
            } catch (e) {
              console.log('Could not parse queue response')
            }
          }
        }
      } catch (fetchError) {
        console.log(`❌ Network error: ${fetchError}`)
      }
    }
    
    if (!response || !response.ok) {
      // Try Gradio Client as fallback
      console.log('🔄 Trying Gradio Client as fallback...')
      
      try {
        const { Client } = await import('@gradio/client')
        const client = await Client.connect('nasark/multimodal-sentiment-demo')
        
        const result = await client.predict("/predict", [
          text || "",
          image || null,
          model
        ]) as { data: any[] }
        
        console.log('✅ Gradio Client success!')
        return NextResponse.json({
          success: true,
          data: result.data[0],
          method: 'gradio-client',
          processingTime: 0
        })
        
      } catch (clientError) {
        console.error('❌ Gradio Client also failed:', clientError)
      }
      
      return NextResponse.json({
        success: false,
        error: 'All connection methods failed',
        details: 'Could not connect to HF Space using any method',
        status: response?.status || 500
      }, { status: 500 })
    }
    
    // Parse successful response
    const result = await response.json()
    console.log('✅ Successful response received')
    
    return NextResponse.json({
      success: true,
      data: result.data?.[0] || result,
      endpoint: successfulEndpoint,
      processingTime: 0
    })
    
  } catch (error: any) {
    console.error('❌ Proxy API Error:', error)
    
    return NextResponse.json({
      success: false,
      error: error.message,
      details: 'Server-side proxy error'
    }, { status: 500 })
  }
}

// Handle queue-based async responses
async function handleQueueResponse(baseUrl: string, eventId: string, maxAttempts: number = 30): Promise<any> {
  console.log(`🔄 Polling queue for event: ${eventId}`)
  
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    await new Promise(resolve => setTimeout(resolve, 1000)) // Wait 1 second
    
    try {
      const pollUrl = `${baseUrl}/${eventId}`
      const pollResponse = await fetch(pollUrl, {
        method: 'GET',
        headers: {
          'Accept': 'application/json',
          'User-Agent': 'NextJS-Proxy/1.0'
        }
      })
      
      if (pollResponse.ok) {
        const pollResult = await pollResponse.json()
        console.log(`📊 Poll attempt ${attempt + 1}:`, pollResult)
        
        if (pollResult.data && pollResult.data[0]) {
          console.log('✅ Queue processing complete!')
          return pollResult.data[0]
        }
      }
      
    } catch (pollError) {
      console.log(`⏳ Poll attempt ${attempt + 1} failed:`, pollError)
    }
  }
  
  console.log('⏰ Queue polling timeout')
  return null
}

export async function GET() {
  return NextResponse.json({
    status: 'Prediction API Proxy is running',
    endpoints: ['/call/predict', '/api/predict', '/predict'],
    methods: ['POST'],
    usage: 'Send POST request with { text, image, model } to get predictions'
  })
}
